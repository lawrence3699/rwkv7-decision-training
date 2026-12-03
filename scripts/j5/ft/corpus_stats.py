"""Token counts of a training split, per source set: what the sampler's cap is derived from (j5ft.data.keep_probability).

    python scripts/j5/ft/corpus_stats.py data/pool-j5/head-corpus-v3/core.jsonl configs/j5ft/stats_core.json

A request's tokens = material + questions (`n_tok_state` + sum of `n_tok_q`: the corpus's own counts of the raw
texts). They go to the request's set when all its questions share one, else to "mixed"; "long" = material of at
least LONG_FROM tokens. The file's size and request count are stored so that a trainer refuses stale numbers.
No model, no tokenizer: plain counting.
"""
import collections, json, os, sys

LONG_FROM = 4096
src, dst = sys.argv[1], sys.argv[2]
tok = collections.defaultdict(lambda: {"short": 0, "long": 0, "requests": 0, "questions": 0})
n = two = other = 0
with open(src, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line); n += 1
        sets = {q["set"] for q in r["questions"]}
        s = sets.pop() if len(sets) == 1 else "mixed"
        t = r["n_tok_state"] + sum(q["n_tok_q"] for q in r["questions"])
        tok[s]["long" if r["n_tok_state"] >= LONG_FROM else "short"] += t
        tok[s]["requests"] += 1; tok[s]["questions"] += len(r["questions"])
        for q in r["questions"]:
            if q["qtype"] != "score" and len(q["options"]) == 2:
                two += 1
            elif q["qtype"] != "score":
                other += 1
total = sum(v["short"] + v["long"] for v in tok.values())
out = {"file": os.path.basename(src), "bytes": os.path.getsize(src), "requests": n, "long_from": LONG_FROM,
       "tokens_total": total, "tokens_long": sum(v["long"] for v in tok.values()),
       "two_option_questions": two, "other_reorderable_questions": other,
       "tokens": {k: tok[k] for k in sorted(tok)}}
json.dump(out, open(dst, "w"), indent=1)
print(f"{n:,} requests, {total:,} tokens, long {out['tokens_long'] / total:.2%}")
for k in sorted(tok, key=lambda k: -(tok[k]['short'] + tok[k]['long'])):
    v = tok[k]; print(f"  {k:22s} {(v['short'] + v['long']) / total:6.2%}  long part {v['long'] / max(1, v['short'] + v['long']):6.2%}  requests {v['requests']:,}")
