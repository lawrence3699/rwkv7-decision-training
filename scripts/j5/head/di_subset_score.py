"""Score a run over a Decision Index rows subset with the kit's own per-benchmark scorer, and turn the ten reasoning
benchmarks into the project's reasoning proxy and its rough leaderboard estimate.

LOCAL / eval-VM only: reads DI suite rows. Prints numbers only.

    PYTHONPATH=src:di/kit python scripts/j5/head/di_subset_score.py --rows di/work/j5-reasoning10.jsonl.gz \
        --results runs/di03-j5-s0/r10/results.jsonl [--out runs/di03-j5-s0/r10/proxy.json]

Reasoning proxy (docs/JEV_V5_4B_PLAN_2026-11-14.md section 2) = mean over the ten benchmarks of the board's "skill"
number: (primary metric - chance) / (1 - chance), floored at 0, in points. Checked on the 2026-11-12 board: this
gives 30.9 for jev-style-2b-v4.2, the value in the plan's table. Chance levels are the board's own (suite.chance_levels).
As on the board, iSarcasmEval counts its headline track only (track A English, F1 of the sarcastic class) and GSM8K is
corrected per track (4-choice, 10-choice) and then averaged.
Estimate: Full ~ 7.2 + 0.82 x proxy (fitted on the 4B tier, leave-one-out error 3.1 points): a signpost, not a score.
"""
import argparse, collections, gzip, json

from decision_index.scoring.report import compact, score

CHANCE = {57: ("MMLU-Pro", 0.1109), 25: ("GPQA Diamond", 0.25), 43: ("CRUXEval", 0.3697), 30: ("GSM8K", 0.175),
          58: ("BBH", 0.3101), 28: ("WinoGrande", 0.5), 12: ("ANLI", 0.3324), 42: ("NLI4CT", 0.486),
          40: ("iSarcasmEval", 0.2227), 64: ("New Yorker", 0.2)}

HEADLINE_TRACK = {40: "iSarcasmEval-A-En"}
PER_TRACK = {30: {"GSM8K-4choice": 0.25, "GSM8K-10choice": 0.10}}

ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True); ap.add_argument("--results", required=True); ap.add_argument("--out", default=None)
a = ap.parse_args()
rows = [json.loads(l) for l in gzip.open(a.rows, "rt") if l.strip()]
ids = {r["_evaluation"]["run_id"] for r in rows}
res = {}
with (gzip.open(a.results, "rt") if a.results.endswith(".gz") else open(a.results)) as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            if r["run_id"] in ids:
                res[r["run_id"]] = compact(r)
by = collections.defaultdict(list)
for r in rows:
    by[int(r["_evaluation"]["catalog_id"])].append(r)
out = {"rows": len(rows), "answered": len(res), "benchmarks": {}}
skills = []
print(f"{'id':>3} {'benchmark':16s} {'rows':>5} {'done':>11}  {'metric':24s} {'value':>6} {'chance':>6} {'skill':>6}")
for cid in sorted(by):
    rs = by[cid]
    name, c = CHANCE.get(cid, (rs[0]["_evaluation"]["dataset"], None))
    if cid in HEADLINE_TRACK:                      # the board scores this benchmark on one track only
        rs = [r for r in rs if r["_evaluation"]["track"] == HEADLINE_TRACK[cid]]
        s = score(rs, res) if rs else {"completed_cases": 0, "selected_cases": 0}
        f1s = list((s.get("positive_f1_by_field") or {}).values())
        v, metric = (sum(f1s) / len(f1s) if f1s else None), "F1 of the positive class"
        skill = None if v is None else max(0.0, (v - c) / (1 - c))
    elif cid in PER_TRACK:                         # corrected per track on the board, then averaged
        s = score(rs, res)
        parts = []
        for track, tc in PER_TRACK[cid].items():
            ts = score([r for r in rs if r["_evaluation"]["track"] == track], res)
            if ts.get("primary_value") is not None and ts["completed_cases"]:
                parts.append((ts["primary_value"], max(0.0, (ts["primary_value"] - tc) / (1 - tc))))
        v = sum(x for x, _ in parts) / len(parts) if len(parts) == len(PER_TRACK[cid]) else None
        skill = sum(y for _, y in parts) / len(parts) if len(parts) == len(PER_TRACK[cid]) else None
        metric = s.get("primary_metric")
    else:
        s = score(rs, res)
        v, metric = s.get("primary_value"), s.get("primary_metric")
        skill = None if v is None or c is None else max(0.0, (v - c) / (1 - c))
    if skill is not None and s["selected_cases"] and s["completed_cases"] == s["selected_cases"]:
        skills.append(skill)
    out["benchmarks"][name] = {"catalog_id": cid, "rows": len(rs), "completed_cases": s["completed_cases"],
                               "selected_cases": s["selected_cases"], "metric": metric, "value": v,
                               "chance": c, "skill": skill}
    f = lambda x: f"{x:6.3f}" if isinstance(x, (int, float)) else f"{'-':>6}"  # noqa: E731
    print(f"{cid:>3} {name[:16]:16s} {len(rs):>5} {s['completed_cases']:>5}/{s['selected_cases']:<5}  "
          f"{(metric or '?')[:24]:24s} {f(v)} {f(c)} {f(skill)}")
if skills:
    proxy = 100 * sum(skills) / len(skills)
    out.update(reasoning_proxy=round(proxy, 2), benchmarks_counted=len(skills), full_estimate=round(7.2 + 0.82 * proxy, 1),
               full_estimate_error=3.1, complete=len(skills) == len(CHANCE))
    print(f"reasoning proxy over {len(skills)} benchmarks: {proxy:.1f}   ->   Full estimate ~ {7.2 + 0.82 * proxy:.1f} (+-3.1; 4B-tier fit)")
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
