"""Profile the J5 text pool for output-block (frozen backbone) training.

Reads data/pool-j5/text-v1/train.jsonl and data/pool-j5/ingest/*/train.jsonl, text rows only.
Writes data/pool-j5/head-corpus-v1/pool_profile.json. No model is loaded.
"""
from __future__ import annotations
import json, sys, collections, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "data" / "pool-j5"
SETS = {"base": POOL / "text-v1" / "train.jsonl"}
for d in sorted((POOL / "ingest").iterdir()):
    if (d / "train.jsonl").exists():
        SETS[d.name] = d / "train.jsonl"

def bucket(n, edges, names):
    for e, nm in zip(edges, names):
        if n <= e:
            return nm
    return names[-1]

LEN_E = [256, 1024, 4096, 8192, 16384, 32768]
LEN_N = ["<=256", "257-1K", "1K-4K", "4K-8K", "8K-16K", "16K-32K", ">32K"]
OPT_E = [2, 5, 10, 26, 52, 255]
OPT_N = ["2", "3-5", "6-10", "11-26", "27-52", "53-255", ">255"]

def is_image(r):
    if r.get("component") == "vision":
        return True
    q = (r.get("n_tok") or {}).get("qwen") or {}
    return bool(q.get("image"))

def main():
    C = collections.Counter
    by_set_comp = collections.defaultdict(lambda: [0, 0, 0])   # rows, row tokens, question tokens
    by_qtype_nopt, by_len, by_soft, by_lang, by_cat = C(), collections.defaultdict(lambda: [0, 0]), C(), C(), C()
    by_set_qtype = C()
    states = {}            # state_key -> [state tokens, n rows, set name]
    image_rows = over32k = multi_valid = 0
    t0 = time.time()
    for name, path in SETS.items():
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if is_image(r):
                    image_rows += 1
                    continue
                nt = r["n_tok"]["rwkv"]
                st, q = int(nt["state"]), int(nt["ins"]) + sum(nt["opts"])
                tot = st + q
                if tot > 32768:
                    over32k += 1
                comp = r.get("component") or "?"
                a = by_set_comp[(name, comp)]
                a[0] += 1; a[1] += tot; a[2] += q
                qt = r["qtype"]
                by_set_qtype[(name, qt)] += 1
                by_qtype_nopt[(qt, bucket(len(r["options"]), OPT_E, OPT_N))] += 1
                b = by_len[bucket(tot, LEN_E, LEN_N)]
                b[0] += 1; b[1] += tot
                by_soft[(name, r.get("soft_source") or ("gold-only" if not r.get("soft") else "soft-unlabelled"))] += 1
                by_lang[r.get("lang") or "?"] += 1
                by_cat[(name, r.get("category") or "?")] += 1
                if len(r.get("valid_idx") or []) > 1:
                    multi_valid += 1
                s = states.get(r["state_key"])
                if s is None:
                    states[r["state_key"]] = [st, 1, name]
                else:
                    s[1] += 1
        print(f"{name}: done at {time.time()-t0:.0f}s", file=sys.stderr)
    grp = C()
    once = collections.defaultdict(lambda: [0, 0])   # set -> distinct states, state tokens counted once
    for st, n, name in states.values():
        grp[bucket(n, [1, 2, 5, 10, 20], ["1", "2", "3-5", "6-10", "11-20", ">20"])] += 1
        o = once[name]; o[0] += 1; o[1] += st
    out = {
        "sets": {k: str(v.relative_to(ROOT)) for k, v in SETS.items()},
        "text_rows": sum(v[0] for v in by_set_comp.values()),
        "text_row_tokens": sum(v[1] for v in by_set_comp.values()),
        "question_tokens": sum(v[2] for v in by_set_comp.values()),
        "image_rows_skipped": image_rows, "rows_over_32768": over32k, "multi_valid_rows": multi_valid,
        "distinct_states": len(states),
        "state_tokens_counted_once": sum(v[1] for v in once.values()),
        "by_set_component": {f"{a}|{b}": v for (a, b), v in sorted(by_set_comp.items())},
        "by_set_qtype": {f"{a}|{b}": v for (a, b), v in sorted(by_set_qtype.items())},
        "by_qtype_noptions": {f"{a}|{b}": v for (a, b), v in sorted(by_qtype_nopt.items())},
        "by_length": by_len, "by_soft_source": {f"{a}|{b}": v for (a, b), v in sorted(by_soft.items())},
        "by_lang": dict(by_lang.most_common()), "questions_per_state": dict(grp),
        "states_once_by_set": once,
        "by_set_category": {f"{a}|{b}": v for (a, b), v in sorted(by_cat.items())},
    }
    dst = POOL / "head-corpus-v1" / "pool_profile.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", dst, f"in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
