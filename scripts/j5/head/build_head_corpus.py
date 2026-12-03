"""Build the training corpus for the J5 output block (frozen RWKV-7 backbone).

Input : data/pool-j5/text-v1/train.jsonl + data/pool-j5/ingest/*/train.jsonl (text rows only, <= 32,768 tokens)
Output: data/pool-j5/head-corpus-v1/{mini,core,dev_ingest,heldout_tasks}.jsonl + manifest.json + heldout_categories.json

One output line = one REQUEST: a material read once + up to MAX_Q questions answered from a forked state.
Sampling is by a hash of the material (state_key), so all questions of a material stay together and the
selection is reproducible. No model is loaded.

Tiers (nested: mini is a subset of core; "full" = every train row that is not held out, read straight from the pool)
  mini  per-task cap for comparison arms
  core  per-task cap for the first full training round
Held out, never in any training tier
  dev_ingest      1% of the materials of the five ingested sets (same tasks as training)
  heldout_tasks   whole task categories (about 5% of the categories of each ingested set): new-task generalisation
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "data" / "pool-j5"
OUT = POOL / "head-corpus-v1"
SETS = {"base": POOL / "text-v1" / "train.jsonl"}
for d in sorted((POOL / "ingest").iterdir()):
    if (d / "train.jsonl").exists():
        SETS[d.name] = d / "train.jsonl"

MAX_TOK = 32768
MAX_Q = 8                      # questions per request; larger groups are split
LONG = 4096                    # rows at least this long form their own stratum
N_SHARD = 64
CAPS = {                       # rows per task category
    "core": {"base": 12000, "decision-mix-large": 1500, "lemon-mix": 1500, "jev-distill-v3": 2000,
             "procedural-choices": 1000, "procedural-typed": 5000},
    "mini": {"base": 400, "decision-mix-large": 150, "lemon-mix": 150, "jev-distill-v3": 200,
             "procedural-choices": 100, "procedural-typed": 400},
}
LONG_KEEP = {"core": 0.30, "mini": 0.03}       # share of the long stratum kept
KEEP_ALL = {("base", "v4S_new_domain")}        # teacher-written new-domain scenarios with soft labels: never capped in core
HELDOUT_MOD = {"decision-mix-large": 20, "lemon-mix": 20, "procedural-choices": 20, "jev-distill-v3": 20,
               "procedural-typed": 9}
HELDOUT_ROWS_PER_CAT = 400
DEV_PCT = 1

BASE_FAMILY = {"di_knowledge": "knowledge", "di_language": "language", "di_retrieval": "retrieval",
               "di_tools": "tools", "di_arts": "arts", "score": "score", "long": "long", "hard_long": "long",
               "new_domain": "new_domain", "public_ingests": "public"}


def h64(*parts: str) -> int:
    return int.from_bytes(hashlib.blake2b("\x1f".join(parts).encode(), digest_size=8).digest(), "big")


def unit(*parts: str) -> float:
    return h64(*parts) / 2.0 ** 64


def family(name: str, r: dict) -> str:
    if name == "base":
        return BASE_FAMILY.get(r.get("component") or "", "general_synth")
    if name == "decision-mix-large":
        c = (r.get("category") or "").split("/")
        return "breadth:" + (c[1] if len(c) > 1 else "other")
    if name == "lemon-mix":
        return "breadth:lemon"
    if name == "jev-distill-v3":
        return "jevdistill"
    return "procedural"


def is_image(r: dict) -> bool:
    if r.get("component") == "vision":
        return True
    q = (r.get("n_tok") or {}).get("qwen") or {}
    return bool(q.get("image"))


def is_heldout_cat(name: str, cat: str) -> bool:
    m = HELDOUT_MOD.get(name)
    return bool(m) and h64("heldout-cat", name, cat) % m == 0


def perm_for(r: dict) -> list[int]:
    n = len(r["options"])
    idx = list(range(n))
    if r["qtype"] == "score":          # ordinal scale: keep the order
        return idx
    idx.sort(key=lambda i: h64("perm", r["id"], str(i)))
    return idx


def slim(name: str, r: dict, tot: int) -> dict:
    nt = r["n_tok"]["rwkv"]
    return {"id": r["id"], "set": name, "category": r.get("category"), "family": family(name, r),
            "source": r.get("source"), "license": r.get("license"), "lang": r.get("lang"),
            "qtype": r["qtype"], "ins": r["ins"], "options": r["options"], "perm": perm_for(r),
            "gold": r.get("valid_idx") or [], "soft": r.get("soft"), "soft_source": r.get("soft_source"),
            "weight": r.get("weight", 1.0), "n_tok_q": int(nt["ins"]) + sum(nt["opts"]),
            "state_key": r["state_key"], "state": r["state"], "n_tok_state": int(nt["state"]), "n_tok_row": tot}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(OUT / "pool_profile.json"))
    args = ap.parse_args()
    prof = json.load(open(args.profile, encoding="utf-8"))
    cat_rows = {tuple(k.split("|", 1)): v for k, v in prof["by_set_category"].items()}
    heldout = sorted([list(k) for k in cat_rows if is_heldout_cat(*k)])
    (OUT / "heldout_categories.json").write_text(json.dumps(heldout, ensure_ascii=False, indent=1), encoding="utf-8")
    hold_set = {tuple(x) for x in heldout}

    shard_dir = OUT / "_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    splits = ("core", "dev_ingest", "heldout_tasks")
    fh = {s: [open(_mk(shard_dir / s) / f"{i:02d}.jsonl", "w", encoding="utf-8") for i in range(N_SHARD)] for s in splits}
    skipped = collections.Counter()
    t0 = time.time()
    for name, path in SETS.items():
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if is_image(r):
                    skipped["image"] += 1; continue
                nt = r["n_tok"]["rwkv"]
                tot = int(nt["state"]) + int(nt["ins"]) + sum(nt["opts"])
                if tot > MAX_TOK:
                    skipped["over_32768"] += 1; continue
                if len(r["options"]) > 255:
                    skipped["over_255_options"] += 1; continue
                cat, sk = r.get("category") or "?", r["state_key"]
                if (name, cat) in hold_set:
                    p = min(1.0, HELDOUT_ROWS_PER_CAT / cat_rows[(name, cat)])
                    if unit("heldout-keep", sk) < p:
                        _w(fh["heldout_tasks"], sk, slim(name, r, tot))
                    else:
                        skipped["heldout_not_sampled"] += 1
                    continue
                if name != "base" and h64("dev", sk) % 100 < DEV_PCT:
                    _w(fh["dev_ingest"], sk, slim(name, r, tot)); continue
                u = unit("train", sk)
                if tot >= LONG:
                    p_core, p_mini = LONG_KEEP["core"], LONG_KEEP["mini"]
                else:
                    n = cat_rows[(name, cat)]
                    p_core, p_mini = min(1.0, CAPS["core"][name] / n), min(1.0, CAPS["mini"][name] / n)
                    if (name, cat) in KEEP_ALL:
                        p_core, p_mini = 1.0, min(1.0, 4 * CAPS["mini"][name] / n)
                if u < p_core:
                    row = slim(name, r, tot)
                    row["mini"] = u < p_mini
                    _w(fh["core"], sk, row)
                else:
                    skipped["train_not_sampled"] += 1
        print(f"{name}: scanned at {time.time() - t0:.0f}s", file=sys.stderr)
    for lst in fh.values():
        for x in lst:
            x.close()

    manifest = {"format": "j5-head-corpus-v1", "max_questions_per_request": MAX_Q, "caps": CAPS, "long_keep": LONG_KEEP,
                "long_threshold": LONG, "skipped": dict(skipped), "heldout_categories": len(heldout), "splits": {}}
    outs = {"core": open(OUT / "core.jsonl", "w", encoding="utf-8"), "mini": open(OUT / "mini.jsonl", "w", encoding="utf-8"),
            "dev_ingest": open(OUT / "dev_ingest.jsonl", "w", encoding="utf-8"),
            "heldout_tasks": open(OUT / "heldout_tasks.jsonl", "w", encoding="utf-8")}
    stats = {k: _Stats() for k in outs}
    for s in splits:
        for i in range(N_SHARD):
            groups = collections.defaultdict(list)
            with open(shard_dir / s / f"{i:02d}.jsonl", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    groups[row["state_key"]].append(row)
            for sk in sorted(groups):
                rows = sorted(groups[sk], key=lambda x: h64("order", x["id"]))
                _emit(outs[s], stats[s], s, sk, rows)
                if s == "core":
                    mini = [x for x in rows if x.get("mini")]
                    if mini:
                        _emit(outs["mini"], stats["mini"], "mini", sk, mini)
    for k, o in outs.items():
        o.close()
        manifest["splits"][k] = stats[k].report()
    for split in ("dev", "cal"):               # the base pool's own held-out splits, regrouped the same way
        st, groups = _Stats(), collections.defaultdict(list)
        with open(POOL / "text-v1" / f"{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                nt = r["n_tok"]["rwkv"]
                tot = int(nt["state"]) + int(nt["ins"]) + sum(nt["opts"])
                if is_image(r) or tot > MAX_TOK or len(r["options"]) > 255:
                    continue
                groups[r["state_key"]].append(slim("base", r, tot))
        with open(OUT / f"{split}_base.jsonl", "w", encoding="utf-8") as o:
            for sk in sorted(groups):
                _emit(o, st, f"{split}_base", sk, sorted(groups[sk], key=lambda x: h64("order", x["id"])))
        manifest["splits"][f"{split}_base"] = st.report()
    shutil.rmtree(shard_dir)
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: {a: v[a] for a in ("requests", "questions", "tokens_forked", "tokens_per_question")}
                      for k, v in manifest["splits"].items()}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _w(files, sk: str, row: dict) -> None:
    files[h64("shard", sk) % N_SHARD].write(json.dumps(row, ensure_ascii=False) + "\n")


class _Stats:
    def __init__(self):
        self.req = self.q = self.tok_fork = self.tok_solo = 0
        self.c = {k: collections.Counter() for k in ("family", "qtype", "set", "lang", "soft", "length", "nq", "nopt")}
        self.tok_family = collections.Counter()
        self.cats = set()

    def add(self, req: dict) -> None:
        qs = req["questions"]
        self.req += 1; self.q += len(qs)
        qt = sum(x["n_tok_q"] for x in qs)
        self.tok_fork += req["n_tok_state"] + qt
        self.tok_solo += req["n_tok_state"] * len(qs) + qt
        self.c["nq"][str(len(qs))] += 1
        row_tok = req["n_tok_state"] + qt
        self.c["length"]["<=256" if row_tok <= 256 else "257-1K" if row_tok <= 1024 else "1K-4K" if row_tok <= 4096
                         else "4K-8K" if row_tok <= 8192 else "8K-16K" if row_tok <= 16384 else "16K-32K+"] += 1
        for x in qs:
            self.c["family"][x["family"]] += 1; self.c["qtype"][x["qtype"]] += 1; self.c["set"][x["set"]] += 1
            self.c["lang"][x.get("lang") or "?"] += 1
            self.c["soft"][x.get("soft_source") or ("soft-unlabelled" if x.get("soft") else "gold-only")] += 1
            n = len(x["options"])
            self.c["nopt"]["2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11-26" if n <= 26 else "27-255"] += 1
            self.tok_family[x["family"]] += x["n_tok_q"] + req["n_tok_state"] / len(qs)
            self.cats.add((x["set"], x["category"]))

    def report(self) -> dict:
        return {"requests": self.req, "questions": self.q, "tokens_forked": self.tok_fork,
                "tokens_per_question": self.tok_solo, "task_categories": len(self.cats),
                **{k: dict(v.most_common()) for k, v in self.c.items()},
                "tokens_forked_by_family": {k: round(v) for k, v in self.tok_family.most_common()}}


def _emit(out, stats: _Stats, split: str, sk: str, rows: list[dict]) -> None:
    for j in range(0, len(rows), MAX_Q):
        chunk = rows[j:j + MAX_Q]
        req = {"rid": f"{split}:{sk}:{j // MAX_Q}", "state_key": sk, "state": chunk[0]["state"],
               "n_tok_state": chunk[0]["n_tok_state"],
               "questions": [{k: v for k, v in x.items() if k not in ("state", "state_key", "n_tok_state", "mini")}
                             for x in chunk]}
        out.write(json.dumps(req, ensure_ascii=False) + "\n")
        stats.add(req)


if __name__ == "__main__":
    main()
