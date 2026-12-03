"""The public Decision Index, computed with the kit's own index code on a SAMPLE of every benchmark of the index
(the reasoning sample + the rest sample of di_panel_rows.py): the "same-skill" probe. REPORT ONLY.

LOCAL / eval-VM only: reads DI suite rows. Prints numbers only.

    PYTHONPATH=src:di/kit python scripts/j5/head/di_panel_score.py \
        --rows di/work/j5-reasoning10-n200.jsonl.gz di/work/j5-panel-rest.jsonl.gz \
        --results runs/di03-j5-s0/<tag>/results.jsonl runs/di03-j5-s0/<tag>-rest/results.jsonl \
        [--base-results <the same two files of another model>] [--bootstrap 300] --out .../panel.json

What is computed. For every benchmark the kit's own value on the sampled rows (decision_index.scoring: the native
metric, the track rules, chance correction, unanswered requests count as wrong), then the kit's own aggregation
(`index02.aggregate`: gold benchmarks weigh 1.2 inside an area, fixed area weights) -> `public_index_on_sample`.
Nothing is re-implemented here; only the rows are fewer.

How to read it.
  * It estimates the model's PUBLIC index (the number a full public run gives), with sampling error: the interval is
    a cluster bootstrap over the sampled cases (whole groups, inside each benchmark). Small benchmarks are rough one
    by one; the total is what the sample is for.
  * The leaderboard's "same-skill" column is measured on the board's own draw: for Jev-Style 2B v4.2 the full public
    run gave 46.74 and the board 44.01. The board's Full also needs its private new-domain score:
    Full ~ 0.607 x same-skill + 0.494 x new-domain + 0.43 (fit on the 2026-10 board). So this is one of two inputs.
  * Next to it the project's old signpost (7.2 + 0.82 x reasoning-ten) is printed by di_subset_score.py. They answer
    different questions; neither chooses a model.
With --base-results the same rows of a second model give the paired difference (same resampled cases for both).
"""
from __future__ import annotations
import argparse, collections, gzip, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "di" / "kit"))

from decision_index.scoring import added, index02                    # noqa: E402
from decision_index.scoring.index import chance_baselines, static_score  # noqa: E402
from decision_index.scoring.report import benchmark_summary, compact  # noqa: E402


def load_rows(paths):
    rows, seen = collections.defaultdict(list), set()
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rid = r["_evaluation"]["run_id"]
                    if rid not in seen:
                        seen.add(rid); rows[int(r["_evaluation"]["catalog_id"])].append(r)
    return rows


def load_results(paths, ids):
    res = {}
    for p in paths:
        with (gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r["run_id"] in ids:
                        res[r["run_id"]] = compact(r)
    return res


def evaluate(rows: dict, results: dict, spec: dict, baselines: dict):
    """(index scores, areas, per-benchmark values) of the kit for these rows: what pipeline.score_run_v02 does."""
    added_ids = {int(n) for n in spec["added"]}
    metrics = {int(n): (m["name"], m["key"]) for n, m in spec.get("metrics", {}).items()}
    base = [r for n, rs in rows.items() if n not in added_ids for r in rs]
    native = {b["catalog_id"]: b for b in benchmark_summary(None, results, "probe", None, rows=base, metrics=metrics)["benchmarks"]}
    for n, rs in rows.items():
        if n in added_ids:
            native[n] = added.report(n, rs, results)
    res = {rid: {"status": r["status"], "answers": (r.get("response") or {}).get("answers", {})} for rid, r in results.items()}
    scored = {n: static_score(n, rows[n], res, baselines) for n in spec["track_scored"] if n in rows}
    values = {}
    for a in spec["areas"]:
        for n in a["benchmarks"]:
            values[n] = index02.benchmark_value(n, spec, scored.get(n), native.get(n))
    scores, areas = index02.aggregate(values, spec)
    return scores, areas, values


def resample(rows: dict, results_list: list, rng: random.Random):
    """One bootstrap replicate: cases (groups) drawn with replacement inside each benchmark. A case drawn k times
    becomes k cases with their own ids, so that the kit's grouping keeps them apart."""
    out = {}
    res = [dict() for _ in results_list]
    for n, rs in rows.items():
        groups = collections.defaultdict(list)
        for r in rs:
            groups[r["_evaluation"]["group_id"]].append(r)
        keys = list(groups)
        new = []
        for j, g in enumerate(rng.choices(keys, k=len(keys))):
            for r in groups[g]:
                ev = r["_evaluation"]; rid = f"{ev['run_id']}#{j}"
                new.append({**r, "_evaluation": {**ev, "group_id": f"{g}#{j}", "run_id": rid}})
                for src, dst in zip(results_list, res):
                    if ev["run_id"] in src:
                        dst[rid] = {**src[ev["run_id"]], "run_id": rid}
        out[n] = new
    return out, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True); ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--base-results", nargs="*", default=[]); ap.add_argument("--edition", default="0.3")
    ap.add_argument("--bootstrap", type=int, default=300); ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec, baselines = index02.spec(a.edition), chance_baselines()
    panel = [int(n) for ar in spec["areas"] for n in ar["benchmarks"]]
    rows = {n: rs for n, rs in load_rows(a.rows).items() if n in panel}
    missing = sorted(set(panel) - set(rows))
    if missing:
        raise SystemExit(f"the rows files do not cover catalog ids {missing}: the probe needs every benchmark of the index")
    ids = {r["_evaluation"]["run_id"] for rs in rows.values() for r in rs}
    results = load_results(a.results, ids)
    base = load_results(a.base_results, ids) if a.base_results else None
    scores, areas, values = evaluate(rows, results, spec, baselines)
    gold = {int(k): v for k, v in spec.get("gold", {}).items()}
    name = {n: rs[0]["_evaluation"]["dataset"] for n, rs in rows.items()}
    area_of = {int(n): ar["id"] for ar in spec["areas"] for n in ar["benchmarks"]}
    answered = sum(1 for i in ids if results.get(i, {}).get("status") == "ok")
    out = {"edition": spec["edition"], "rows": len(ids), "answered": answered, "benchmarks_covered": len(rows),
           "public_index_on_sample": round(scores["balanced_skill"], 2), "raw_index_on_sample": round(scores["balanced_raw"], 2),
           "areas": {ar["id"]: {"skill": round(100 * ar["skill"], 2), "benchmarks": ar["n"]} for ar in areas}, "benchmarks": {}}
    print(f"{'id':>3} {'benchmark':30s} {'area':9s} {'rows':>5} {'cases':>5} {'value':>6} {'chance':>6} {'skill':>6} {'weight':>6}")
    for n in panel:
        v = values[n]
        cases = len({r["_evaluation"]["group_id"] for r in rows[n]})
        out["benchmarks"][str(n)] = {"benchmark": name[n], "area": area_of[n], "rows": len(rows[n]), "cases": cases, "value": v["raw"],
                                     "chance": v.get("random"), "skill": v["skill"], "coverage": v["coverage"], "weight_in_area": gold.get(n, 1.0)}
        f = lambda x: f"{x:6.3f}" if isinstance(x, (int, float)) else f"{'-':>6}"  # noqa: E731
        print(f"{n:>3} {name[n][:30]:30s} {area_of[n]:9s} {len(rows[n]):>5} {cases:>5} {f(v['raw'])} {f(v.get('random'))} {f(v['skill'])} {gold.get(n, 1.0):>6.1f}")
    if answered < len(ids):
        print(f"WARNING: {len(ids) - answered} of {len(ids)} sampled requests have no ok answer; they count as wrong (the kit's rule)")
    d0 = None
    if base is not None:
        b_scores, b_areas, _ = evaluate(rows, base, spec, baselines)
        d0 = scores["balanced_skill"] - b_scores["balanced_skill"]
        out["base"] = {"public_index_on_sample": round(b_scores["balanced_skill"], 2), "difference": round(d0, 2),
                       "areas": {ar["id"]: round(100 * ar["skill"], 2) for ar in b_areas}}
    if a.bootstrap:
        rng = random.Random(a.seed)
        reps, diffs = [], []
        for _ in range(a.bootstrap):
            rr, rs = resample(rows, [results] + ([base] if base is not None else []), rng)
            s = evaluate(rr, rs[0], spec, baselines)[0]["balanced_skill"]
            reps.append(s)
            if base is not None:
                diffs.append(s - evaluate(rr, rs[1], spec, baselines)[0]["balanced_skill"])
        q = lambda xs, p: sorted(xs)[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))]  # noqa: E731
        out["interval_95"] = [round(q(reps, 0.025), 2), round(q(reps, 0.975), 2)]; out["bootstrap"] = a.bootstrap
        if diffs:
            out["base"]["difference_interval_95"] = [round(q(diffs, 0.025), 2), round(q(diffs, 0.975), 2)]
            out["base"]["replicates_above_zero"] = sum(d > 0 for d in diffs)
    print("areas (skill, points): " + "   ".join(f"{k} {v['skill']:.1f}" for k, v in out["areas"].items()))
    line = f"public index on the sample: {out['public_index_on_sample']:.2f}"
    if "interval_95" in out:
        line += f"  (95% {out['interval_95'][0]:.2f} .. {out['interval_95'][1]:.2f}, sampling error only)"
    print(line)
    if base is not None:
        b = out["base"]
        print(f"other model on the same rows: {b['public_index_on_sample']:.2f}   difference {b['difference']:+.2f}"
              + (f"  (95% {b['difference_interval_95'][0]:+.2f} .. {b['difference_interval_95'][1]:+.2f})" if "difference_interval_95" in b else ""))
    print("report only: no model, snapshot or setting is chosen by this number")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
