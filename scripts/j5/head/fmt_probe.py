"""Ways of ASKING the untrained model, compared on our own held-out questions (stock readout, no output block, no
Decision Index row): plain, two option orders, worked examples in front (few-shot), position prior, and combinations.
A quick check before the leaderboard-sample runs: it shows that the options work on the real model and what they do
on tasks that come from public datasets (generated families are left out: jevdistill, procedural).

    python scripts/j5/head/fmt_probe.py --revision <commit> --requests data/pool-j5/head-corpus-v3/heldout_gate.jsonl \
        --fewshot data/pool-j5/fewshot/fewshot-v1.json --prior data/pool-j5/fewshot/prior-v1.json --out runs/fmt/probe.json
    python scripts/j5/head/fmt_probe.py --tiny-ref-dir <dir> --device cpu --per-task 3 ...            # CPU flow test
"""
import argparse, collections, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))
import numpy as np
import torch
from j5head.loading import DEFAULT_MODEL, load_backbone, resolve_revision
from j5head.predict import Predictor, fewshot_key

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--revision", default=None)
ap.add_argument("--requests", required=True); ap.add_argument("--per-task", type=int, default=60)
ap.add_argument("--fewshot", required=True); ap.add_argument("--prior", required=True)
ap.add_argument("--drop-families", default="jevdistill,procedural"); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None); ap.add_argument("--out", default=None)
a = ap.parse_args()

drop, per = set(a.drop_families.split(",")), collections.Counter()
items = []                                                  # (request of one question, gold indices, task, bucket)
for line in open(a.requests, encoding="utf-8"):
    r = json.loads(line)
    for q in r["questions"]:
        if q.get("family") in drop or not q.get("gold") or per[q["category"]] >= a.per_task:
            continue
        per[q["category"]] += 1
        items.append(({"state": r["state"], "questions": [{"ins": q["ins"], "options": q["options"], "qtype": q["qtype"]}]},
                      set(q["gold"]), q["category"], fewshot_key(q)))
print(f"{len(items):,} questions of {len(per)} tasks (at most {a.per_task} per task)", flush=True)

rev = None if a.tiny_ref_dir else resolve_revision(a.model, a.revision)
net, enc = load_backbone(a.model, rev, a.device, a.tiny_ref_dir)
variants = {"plain": {}, "two orders": {"orders": ("given", "reverse")},
            "few-shot": {"fewshot": a.fewshot}, "few-shot + two orders": {"fewshot": a.fewshot, "orders": ("given", "reverse")},
            "prior": {"prior": a.prior}, "prior + two orders": {"prior": a.prior, "orders": ("given", "reverse")}}
res, out = {}, {"questions": len(items), "tasks": len(per), "variants": {}}
for name, kw in variants.items():
    pred = Predictor(net, enc, **kw)
    t, ok, first = time.time(), [], []
    for s in range(0, len(items), a.batch):
        part = items[s:s + a.batch]
        for (req, gold, _, key), probs in zip(part, pred([x[0] for x in part])):
            k = int(np.argmax(probs[0])); ok.append(k in gold)
            if len(probs[0]) == 2:
                first.append(k == 0)
    ok = np.array(ok, dtype=float); res[name] = ok
    by = collections.defaultdict(list)
    for (_, _, task, _), x in zip(items, ok):
        by[task].append(x)
    bk = collections.defaultdict(list)
    for (_, _, _, key), x in zip(items, ok):
        bk[key].append(x)
    d = ok - res["plain"]
    rng = np.random.default_rng(0); boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    row = {"acc": float(ok.mean()), "acc_by_task": float(np.mean([np.mean(v) for v in by.values()])),
           "vs_plain": float(d.mean()), "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
           "first_option_rate_2opt": float(np.mean(first)) if first else None,
           "by_bucket": {k: [len(v), float(np.mean(v))] for k, v in sorted(bk.items())}, "seconds": round(time.time() - t, 1)}
    out["variants"][name] = row
    print(f"{name:22s} acc {100 * row['acc']:.1f} | by task {100 * row['acc_by_task']:.1f} | vs plain {100 * row['vs_plain']:+.1f} "
          f"({100 * row['ci95'][0]:+.1f} .. {100 * row['ci95'][1]:+.1f}) | 2-option questions picking the first: "
          f"{'-' if row['first_option_rate_2opt'] is None else f'{100 * row['first_option_rate_2opt']:.1f}%'} | "
          + " ".join(f"{k} {100 * v[1]:.1f}" for k, v in row["by_bucket"].items()) + f" | {row['seconds']} s", flush=True)
    del pred
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
print("FMT PROBE DONE")
