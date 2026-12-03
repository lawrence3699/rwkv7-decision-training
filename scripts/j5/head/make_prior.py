"""Position prior of the stock readout, for j5head.predict.Predictor(prior=...).

For every (question type | number of options) with at least --min-n questions: the mean log-probability the untrained
model gives to each DISPLAY position, minus its mean over positions. Subtracting it removes the part of the model's
preference for a position that does not depend on the question (no labels are used). Score questions are left alone
(their order carries meaning). Source: stored probabilities of an S0 feature cache of OUR OWN questions (no model
is run, no Decision Index row is read).

    python scripts/j5/head/make_prior.py --cache runs/2026-11-26-s0/cache/s0/probe.qfirst.paren.v3 --out data/pool-j5/fewshot/prior-v1.json
"""
import argparse, collections, glob, json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); ap.add_argument("--min-n", type=int, default=40)
a = ap.parse_args()
g = collections.defaultdict(list)
for mp in sorted(glob.glob(a.cache + "/meta-*.jsonl")):
    z = np.load(mp.replace("meta-", "z0-").replace(".jsonl", ".npy"))
    for i, line in enumerate(open(mp, encoding="utf-8")):
        m = json.loads(line); n = m["n_opt"]
        if m["qtype"] == "score":
            continue
        lp = z[i, :n].astype(np.float64)
        g[f"{m['qtype']}|{n}"].append(lp - (np.log(np.exp(lp - lp.max()).sum()) + lp.max()))
out = {k: [round(float(x), 5) for x in (np.mean(v, 0) - np.mean(v))] for k, v in sorted(g.items()) if len(v) >= a.min_n}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
for k, v in out.items():
    print(f"{k:11s} n {len(g[k]):5d}  bias per position: {' '.join(f'{x:+.2f}' for x in v[:10])}{' ...' if len(v) > 10 else ''}")
print("wrote", a.out, "|", len(out), "buckets")
