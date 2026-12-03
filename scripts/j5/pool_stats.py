"""Coverage statistics of the J5 text pool: base text-v1 train + every ingest (data/pool-j5/ingest/*/train.jsonl).

    python scripts/j5/pool_stats.py [--out data/pool-j5/coverage.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_lib as L  # noqa: E402


def _chunk(args):
    path, start, end = args
    c = collections.Counter()
    states = collections.Counter()
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            r = json.loads(line)
            nt = r["n_tok"]["rwkv"]
            tok = nt["state"] + nt["ins"] + sum(nt["opts"])
            img = bool(r.get("images"))
            c["rows"] += 1
            c["tok"] += tok
            c[f"src|{r['source']}"] += 1
            c[f"cat|{r['category']}"] += 1
            c[f"comp|{r['component']}"] += 1
            c[f"lang|{r['lang']}"] += 1
            c[f"qtype|{r['qtype']}"] += 1
            c[f"softsrc|{r.get('soft_source')}"] += 1
            c[f"nopt|{min(len(r['options']), 12)}"] += 1
            c[f"len|{'<256' if tok < 256 else '<1k' if tok < 1024 else '<4k' if tok < 4096 else '<8k' if tok < 8192 else '<16k' if tok < 16384 else '16k+'}"] += 1
            c["image_rows"] += img
            c["multi_valid"] += len(r["valid_idx"]) > 1
            states[r["state_key"]] += 1
    return dict(c), dict(states)


def stats(path: Path, workers: int = 8) -> dict:
    size = path.stat().st_size
    step = max(1, size // (workers * 4))
    jobs = [(str(path), s, min(size, s + step)) for s in range(0, size, step)]
    total, states = collections.Counter(), collections.Counter()
    with mp.Pool(workers) as pool:
        for c, s in pool.imap_unordered(_chunk, jobs):
            total.update(c)
            states.update(s)
    out = {"rows": total["rows"], "rwkv_tokens": total["tok"], "image_rows": total["image_rows"],
           "multi_valid_rows": total["multi_valid"], "distinct_states": len(states),
           "rows_sharing_a_state": sum(v for v in states.values() if v > 1),
           "state_tokens_note": "rwkv_tokens counts the state once per row"}
    for key in ("src", "cat", "comp", "lang", "qtype", "softsrc", "nopt", "len"):
        out[key] = dict(collections.Counter({k.split("|", 1)[1]: v for k, v in total.items()
                                             if k.startswith(key + "|")}).most_common())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(L.POOL / "coverage.json"))
    ap.add_argument("--only", default=None, help="one part name (base or an ingest name)")
    a = ap.parse_args()
    parts = {"base": L.BASE / "train.jsonl"}
    parts.update({p.parent.name: p for p in sorted(L.INGEST.glob("*/train.jsonl")) if not p.parent.name.startswith("_")})
    out_path = Path(a.out)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name, path in parts.items():
        if a.only and name != a.only:
            continue
        res[name] = stats(path)
        print(f"{name:24} rows {res[name]['rows']:>9,}  tokens {res[name]['rwkv_tokens'] / 1e6:>7.1f}M  sources "
              f"{len(res[name]['src']):>4}  categories {len(res[name]['cat']):>4}  states {res[name]['distinct_states']:>8,}",
              flush=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
