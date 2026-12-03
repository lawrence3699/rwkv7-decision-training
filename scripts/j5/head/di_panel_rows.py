"""Write a stratified sample of the benchmarks of the public Decision Index that the reasoning sample does NOT cover
(for `scripts/di_run_shard.py --rows`), so that the two files together touch every benchmark of the index.

LOCAL / eval-VM only: the output holds DI suite rows. Keep it under di/work/ on the machine that built the suite;
never upload, copy or commit it. Prints numbers only. Evaluation only: nothing here is ever read by training code.

    PYTHONPATH=src:di/kit python scripts/j5/head/di_panel_rows.py --suite-dir di/suite-0.3 \
        --out di/work/j5-panel-rest.jsonl.gz

Why (DECISIONS 2026-11-29, point 3): the project's estimate of a leaderboard score reads ten reasoning benchmarks
only. 27 of the 37 benchmarks of the index are other skills (shopping relevance, intent classes, tool calls, the home
appliance cases, aspect sentiment, ...), which is where the v4 corpus adds most of its data. This sample makes those
visible. REPORT ONLY: no model, snapshot or setting is ever chosen by it.

Which benchmarks: the areas of the kit's own index definition (`index02.spec`) minus the ten of the reasoning sample
(`di_subset_rows.SETS["reasoning10"]`, already cut by vm_s0b_setup.sh).
How many: `CAPS` requests per benchmark (default `--per-benchmark`), chosen so that a run costs about as much as two
runs of the reasoning sample; benchmarks whose requests carry dozens of questions get fewer requests, the 88 home
appliance cases are all kept.
Strata: inside a benchmark, its tracks; for the intent and shopping classifiers (scored by macro-F1) also the gold
class, with at least `MIN_PER_CLASS` requests per class, so that no class of the label set is missing from the
sample. A stratum gets its proportional share (largest remainders); inside a stratum the smallest sha256(group_id)
first, whole groups only, exactly as di_subset_rows.py picks.
"""
from __future__ import annotations
import argparse, collections, gzip, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "di" / "kit"))

REASONING10 = (57, 25, 43, 30, 58, 28, 12, 42, 40, 64)            # catalog ids of di_subset_rows.SETS["reasoning10"]
CAPS = {11: 60, 38: 80, 36: 40, 2: 40, 3: 100, 22: 100, 9: 0,     # long or many-question requests (0 = every request)
        4: 385, 5: 360, 37: 200}                                  # macro-F1 over 77 / 151 / 4 classes
BY_CLASS = {4: 4, 5: 2, 37: 0}                                    # benchmark -> MIN_PER_CLASS (0 = proportional only)


def allocate(sizes: dict, cap: int, floor: int) -> dict:
    """Requests per stratum: proportional to its size (largest remainders), at least `floor`, at most its size."""
    total = sum(sizes.values())
    if not cap or cap >= total:
        return dict(sizes)
    want = {k: cap * v / total for k, v in sizes.items()}
    out = {k: min(sizes[k], max(floor, int(want[k]))) for k in sizes}
    left = cap - sum(out.values())
    for k in sorted(sizes, key=lambda k: (-(want[k] - int(want[k])), str(k))):
        if left <= 0:
            break
        if out[k] < sizes[k]:
            out[k] += 1; left -= 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", required=True); ap.add_argument("--edition", default=None)
    ap.add_argument("--per-benchmark", type=int, default=150)
    ap.add_argument("--cap", action="append", default=[], help="CATALOG_ID=N: another request cap for one benchmark")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    caps = {**CAPS, **{int(k): int(v) for k, _, v in (c.partition("=") for c in args.cap)}}
    from decision_index.suite.io import Suite
    from decision_index.scoring import index02
    suite = Suite(args.suite_dir, args.edition)
    spec = index02.spec(suite.edition["id"])
    area = {int(n): a["id"] for a in spec["areas"] for n in a["benchmarks"]}
    want = set(area) - set(REASONING10)
    excluded = suite.excluded()
    groups = collections.defaultdict(list)                       # (benchmark, group_id) -> lines
    stratum, name = {}, {}
    for p in suite.row_paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                ev = r["_evaluation"]; n = int(ev["catalog_id"])
                if n not in want or ev["run_id"] in excluded or not suite.in_edition(ev):
                    continue
                key = (n, str(ev["group_id"]))
                groups[key].append(line); name[n] = ev["dataset"]
                label = None
                if n in BY_CLASS and len(r["questions"]) == 1:
                    (k, q), = r["questions"].items()
                    g = r["expected"][k]
                    label = json.dumps(q["criteria"].get(str(g), g), sort_keys=True, ensure_ascii=False) if q["type"] == "choice" else str(g)
                stratum[key] = (ev["track"], label)
    missing = want - set(name)
    if missing:
        raise SystemExit(f"no rows for catalog ids: {sorted(missing)}")
    report, kept_lines = {}, []
    for n in sorted(want):
        keys = [k for k in groups if k[0] == n]
        by = collections.defaultdict(list)
        for k in keys:
            by[stratum[k]].append(k)
        sizes = {s: sum(len(groups[k]) for k in ks) for s, ks in by.items()}
        quota = allocate(sizes, caps.get(n, args.per_benchmark), BY_CLASS.get(n, 0))
        took = collections.Counter()
        for s, ks in by.items():
            for k in sorted(ks, key=lambda k: hashlib.sha256(k[1].encode()).hexdigest()):
                if took[s] + len(groups[k]) > quota[s] and took[s]:
                    continue                                      # whole groups only; a stratum always gets its first group
                if took[s] >= quota[s]:
                    break
                took[s] += len(groups[k]); kept_lines.extend(groups[k])
        report[str(n)] = {"benchmark": name[n], "area": area[n], "requests": sum(took.values()), "of": sum(sizes.values()),
                          "strata": len(by), "strata_sampled": sum(1 for s in by if took[s])}
    with gzip.open(args.out, "wt") as out:
        out.writelines(kept_lines)
    print(json.dumps({"out": args.out, "edition": suite.edition["id"], "benchmarks": len(report), "rows": len(kept_lines),
                      "by_benchmark": report}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
