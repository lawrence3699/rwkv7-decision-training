"""What a training config will read, measured without a model: a sample of its windows is rendered exactly as the
trainer renders them (same plan, same tokenizer) and the token counts are scaled to the whole run.

    python scripts/j5/ft/plan_stats.py --config configs/j5ft/main_b.json [--windows 12] [--out runs/ft29-plan/main_b.json]

Reported: tokens per pass (forked reading: preamble once + every answer block), optimizer steps, the token share of
each source set and of the capped sets together, the share of long materials, how many answer blocks are second
option orders, micro-batch sizes. `--windows 0` renders every window (exact, slow on the full corpus).
"""
import argparse, collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import train_ft
from j5ft.data import Plan, keep_probability, line_offsets, n_windows, windows
from rwkv_tok import RwkvWorldTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--windows", type=int, default=12); ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = train_ft.merge(train_ft.DEFAULTS, json.load(open(a.config, encoding="utf-8")))
dc, bc, rc = cfg["data"], cfg["batching"], cfg["render"]
enc = RwkvWorldTokenizer().encode
codes = json.load(open(ROOT / "src" / "j5head" / "option_codes.json"))["codes"]
offsets = line_offsets(dc["requests"])
stats = json.load(open(dc["stats"]))
x = keep_probability(stats, dc["cap"]["sets"], dc["cap"]["reduce"], dc["cap"]["share"], dc["long_boost"]) if dc["cap"] else 1.0
keep = {s: round(x, 6) for s in dc["cap"]["reduce"]} if dc["cap"] else {}
plan = Plan(requests=dc["requests"], layout=rc["layout"], cue=rc["cue"], opt_rule=rc["opt_rule"], max_tokens=rc["max_tokens"],
            epochs=dc["epochs"], window=dc["window"], seed=cfg["seed"], pair_share=dc["pair_share"], pair_share_2opt=dc["pair_share_2opt"],
            solo_share=dc["solo_share"], keep=keep, long_boost=dc["long_boost"], max_unit_tokens=dc["max_unit_tokens"],
            micro_tokens=bc["micro_tokens"], ans_tokens=bc["ans_tokens"], max_seqs=bc["max_seqs"], limit_requests=dc["limit_requests"])
per_pass = n_windows(plan, len(offsets)); total = sum(per_pass)
pick = list(range(per_pass[0])) if not a.windows or a.windows >= per_pass[0] else \
    sorted(np.random.default_rng(1).choice(per_pass[0], a.windows, replace=False).tolist())
tok = collections.Counter(); by_set = collections.Counter(); counts = collections.Counter(); micro = []
for w in pick:                                              # each window is a pure function of (seed, pass, window)
    _, _, _, bs, c = next(iter(windows(plan, offsets, enc, codes, 0, w)))
    counts.update(c); counts["windows"] += 1
    for b in bs:
        micro.append(sum(rr.n_tokens_forked for _, rr, _ in b)); counts["micro_batches"] += 1
        for unit, rr, rows in b:
            n_pre, n_ans = len(rr.preamble), sum(len(x.ids) for x in rr.answers)
            tok["preamble"] += n_pre; tok["answers"] += n_ans
            tok["second_order_answers"] += sum(len(rr.answers[i].ids) for i, (_, sec) in enumerate(rows) if sec)
            tok["long"] += (n_pre + n_ans) if n_pre >= plan.long_from else 0
            sets = {q["set"] for q in unit["questions"]}
            by_set[sets.pop() if len(sets) == 1 else "mixed"] += n_pre + n_ans
            counts["units"] += 1; counts["answer_blocks"] += len(rows); counts["second_order_blocks"] += sum(sec for _, sec in rows)
n_tok = tok["preamble"] + tok["answers"]; scale = total / len(pick)
res = {"config": a.config, "windows_sampled": len(pick), "windows_total": total, "passes": plan.epochs, "keep": keep,
       "tokens_per_window": round(n_tok / len(pick)), "tokens_total_estimate": round(n_tok * scale),
       "optimizer_steps_estimate": round(n_tok * scale / bc["step_tokens"]),
       "share": {"preamble": tok["preamble"] / n_tok, "answers": tok["answers"] / n_tok, "second_order_answers": tok["second_order_answers"] / n_tok,
                 "long_material_units": tok["long"] / n_tok,
                 "capped_sets": sum(by_set[s] for s in (dc["cap"]["sets"] if dc["cap"] else [])) / n_tok},
       "share_by_set": {k: v / n_tok for k, v in by_set.most_common()},
       "micro_batch_tokens": {"mean": float(np.mean(micro)), "p50": float(np.median(micro)), "p95": float(np.percentile(micro, 95)), "max": int(max(micro))},
       "counts_in_sample": dict(counts)}
print(json.dumps(res, indent=1))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
