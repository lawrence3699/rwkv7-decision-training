"""Turn a Qwen-tokenised training pool (rows with ``pieces``: prefix / head / opts token ids, old "sb" layout) into
a model-agnostic TEXT pool that any renderer (RWKV J5, or the Qwen control arm) can lay out again.

    python scripts/j5/convert_pool_to_text.py --src <dir with train.jsonl dev.jsonl cal.jsonl> \
        --out data/pool-j5/text-v1 [--splits train dev cal] [--workers 8] [--limit N]

One output row (JSON line):
    id, group_id, split, source, category, component, lang, license, qtype, weight
    state      the serialised state exactly as the old renderer saw it (images as <|image_k|> markers)
    ins        the question instructions
    options    option texts in canonical order (what the old renderer printed after "- ")
    names, valid_idx, soft          labels, unchanged
    images     (image rows only) the old image metadata
    meta       unchanged
    state_key  sha1 of the state text (rows with the same key can be asked together in one request)
    n_tok      {"qwen": {"state", "ins", "opts"}, "rwkv": {"state", "ins", "opts"}}  token counts of the bare texts
    old        {"layout", "template", "max_len", "head_max", "n_tokens"}  what the Qwen pool recorded

Nothing is truncated or dropped; rows that fail a wrapper check are written to ``<split>.rejects.jsonl`` with the
reason. Counts land in ``manifest.json``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rwkv_tok import RwkvWorldTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
QWEN_TOKENIZER = ROOT / "models/bases/Qwen--Qwen3.5-2B/15852e8c16360a2fea060d615a32b45270f8a8fc/tokenizer.json"
STATE_HEAD, STATE_TAIL, OPTIONS_TAIL = "State:\n", "\n\n", "\nOptions:\n"

_qwen = _rwkv = _vision = None


def _init():
    global _qwen, _rwkv, _vision
    from tokenizers import Tokenizer
    _qwen = Tokenizer.from_file(str(QWEN_TOKENIZER))
    _rwkv = RwkvWorldTokenizer()
    _vision = tuple(_qwen.token_to_id(t) for t in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))


def _dec(ids) -> str:
    return _qwen.decode(ids, skip_special_tokens=False) if ids else ""


def _state_text(prefix: list[int]) -> tuple[str, int]:
    """Decode the prefix; image spans (<start> pad* <end>) become <|image_k|> markers. Returns (text, n_images)."""
    start, pad, end = _vision
    if start is None or start not in prefix:
        return _dec(prefix), 0
    parts, k, i, last = [], 0, 0, 0
    while i < len(prefix):
        if prefix[i] == start:
            j = i + 1
            while j < len(prefix) and prefix[j] == pad:
                j += 1
            if j >= len(prefix) or prefix[j] != end:
                raise ValueError("unterminated image span")
            k += 1
            parts.append(_dec(prefix[last:i]) + f"<|image_{k}|>")
            i = last = j + 1
        else:
            i += 1
    parts.append(_dec(prefix[last:]))
    return "".join(parts), k


def convert_row(row: dict) -> dict:
    p = row["pieces"]
    qtype = p["qtype"]
    text, n_img = _state_text(p["prefix"])
    if not (text.startswith(STATE_HEAD) and text.endswith(STATE_TAIL)):
        raise ValueError("prefix wrapper")
    state = text[len(STATE_HEAD):len(text) - len(STATE_TAIL)]
    head = _dec(p["head"])
    opener = f"Question [{qtype}]: "
    if not (head.startswith(opener) and head.endswith(OPTIONS_TAIL)):
        raise ValueError("head wrapper")
    ins = head[len(opener):len(head) - len(OPTIONS_TAIL)]
    options = [_dec(o) for o in p["opts"]]
    names = list(p["names"])
    if len(options) != len(names) or names != list(row.get("names", names)):
        raise ValueError("option/name mismatch")
    images = p.get("images") or (row.get("meta") or {}).get("images")
    if n_img != (len(images) if images else 0):
        raise ValueError("image count mismatch")
    out = {k: row.get(k) for k in ("id", "group_id", "split", "source", "category", "component", "lang", "license")}
    out.update(
        qtype=qtype, weight=row.get("weight", 1.0), state=state, ins=ins, options=options, names=names,
        valid_idx=row.get("valid_idx"), soft=row.get("soft"))
    if images:
        out["images"] = images
    out["meta"] = row.get("meta") or {}
    out["state_key"] = hashlib.sha1(state.encode("utf-8")).hexdigest()[:20]
    n_img_tokens = sum(int(im.get("n_tokens", 0)) + 2 for im in images) if images else 0
    out["n_tok"] = {
        "qwen": {"state": len(p["prefix"]) - n_img_tokens, "ins": len(p["head"]), "opts": [len(o) for o in p["opts"]],
                 "image": n_img_tokens},
        "rwkv": {"state": _rwkv.count(state), "ins": _rwkv.count(ins), "opts": [_rwkv.count(o) for o in options]},
    }
    out["old"] = {"layout": row.get("render_layout") or p.get("layout"), "template": p.get("template"),
                  "max_len": row.get("max_len"), "head_max": row.get("head_max"), "n_tokens": row.get("n_tokens")}
    return out


def _work(lines: list[str]) -> tuple[list[str], list[str], dict]:
    good, bad, st = [], [], collections.Counter()
    for line in lines:
        row = json.loads(line)
        try:
            out = convert_row(row)
        except Exception as e:  # noqa: BLE001 - every failure is recorded with its reason
            bad.append(json.dumps({"id": row.get("id"), "reason": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
            st["rejected"] += 1
            continue
        good.append(json.dumps(out, ensure_ascii=False))
        r, q = out["n_tok"]["rwkv"], out["n_tok"]["qwen"]
        rt, qt = r["state"] + r["ins"] + sum(r["opts"]), q["state"] + q["ins"] + sum(q["opts"])
        st["rows"] += 1
        st["rwkv_tokens"] += rt
        st["qwen_tokens"] += qt
        st["chars"] += len(out["state"]) + len(out["ins"]) + sum(map(len, out["options"]))
        st["image_rows"] += 1 if out.get("images") else 0
        st["soft_rows"] += 1 if out["soft"] is not None else 0
        st[f"qtype:{out['qtype']}"] += 1
        st[f"component:{out['component']}"] += 1
        st[f"component_rwkv_tokens:{out['component']}"] += rt
        st[f"license:{out['license']}"] += 1
        st[f"lang:{out['lang']}"] += 1
        for cap in (2048, 8192, 16384, 32768):
            st[f"rwkv_over_{cap}"] += 1 if rt > cap else 0
            st[f"qwen_over_{cap}"] += 1 if qt > cap else 0
        st["options_over_52"] += 1 if len(out["options"]) > 52 else 0
    return good, bad, dict(st)


def _batches(path: Path, size: int, limit: int | None):
    batch, n = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            batch.append(line)
            n += 1
            if len(batch) >= size:
                yield batch
                batch = []
            if limit and n >= limit:
                break
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "cal"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source_dir": str(src), "format": "j5-text-v1", "qwen_tokenizer": str(QWEN_TOKENIZER.relative_to(ROOT)),
                "rwkv_vocab": "rwkv_vocab_v20230424.txt", "splits": {}}
    with mp.Pool(a.workers, initializer=_init) as pool:
        for split in a.splits:
            path = src / f"{split}.jsonl"
            if not path.exists():
                print(f"[skip] {path} not found")
                continue
            t0, total = time.time(), collections.Counter()
            with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fo, \
                    open(out / f"{split}.rejects.jsonl", "w", encoding="utf-8") as fr:
                for i, (good, bad, st) in enumerate(pool.imap(_work, _batches(path, a.batch, a.limit), chunksize=1)):
                    if good:
                        fo.write("\n".join(good) + "\n")
                    if bad:
                        fr.write("\n".join(bad) + "\n")
                    total.update(st)
                    if i % 200 == 0:
                        print(f"  [{split}] {total['rows']:,} rows  {time.time() - t0:.0f}s", flush=True)
            manifest["splits"][split] = dict(sorted(total.items()))
            manifest["splits"][split]["seconds"] = round(time.time() - t0, 1)
            print(f"[{split}] rows {total['rows']:,}  rejected {total['rejected']:,}  "
                  f"qwen {total['qwen_tokens'] / 1e6:.1f}M  rwkv {total['rwkv_tokens'] / 1e6:.1f}M  "
                  f"{time.time() - t0:.0f}s", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("manifest ->", out / "manifest.json")


if __name__ == "__main__":
    main()
