"""Write the in-edition rows of some Decision Index benchmarks to one rows file (for `scripts/di_run_shard.py --rows`).

LOCAL / eval-VM only: the output holds DI suite rows. Keep it under di/work/ on the machine that built the suite;
never upload, copy or commit it. Prints numbers only.

    PYTHONPATH=src:di/kit python scripts/j5/head/di_subset_rows.py --suite-dir di/suite-0.3 --set reasoning10 \
        --out di/work/j5-reasoning10.jsonl.gz

`--set reasoning10` = the ten benchmarks whose public scores the project averages as its reasoning proxy
(docs/JEV_V5_4B_PLAN_2026-11-14.md §2); `--datasets "A,B"` picks by the kit's own dataset names instead.
`--per-dataset N` keeps at most N rows per dataset: the N smallest sha256(run_id), whole groups only.
"""
from __future__ import annotations
import argparse, collections, gzip, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "di" / "kit"))

SETS = {"reasoning10": ["MMLU-Pro", "GPQA Diamond", "CRUXEval", "GSM8K", "BBH fixed-option tasks", "WinoGrande", "ANLI",
                        "NLI4CT", "iSarcasmEval", "New Yorker caption matching"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", required=True); ap.add_argument("--edition", default=None)
    ap.add_argument("--set", default=None, choices=list(SETS)); ap.add_argument("--datasets", default=None)
    ap.add_argument("--per-dataset", type=int, default=0, help="0 = every row")
    ap.add_argument("--cap", action="append", default=[], help="DATASET=N: a different row cap for one dataset")
    ap.add_argument("--headline-tracks", action="store_true",
                    help="of a benchmark the board scores on one track (kit constants HEADLINE), keep that track only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    caps = {k: int(v) for k, _, v in (c.partition("=") for c in args.cap)}
    from decision_index.suite.io import Suite
    from decision_index import constants as C
    want = set(SETS[args.set] if args.set else [d.strip() for d in (args.datasets or "").split(",") if d.strip()])
    if not want:
        raise SystemExit("--set or --datasets")
    suite = Suite(args.suite_dir, args.edition)
    groups = collections.defaultdict(list)                      # (dataset, group_id) -> lines
    for p in suite.row_paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                ev = json.loads(line)["_evaluation"]
                head = C.HEADLINE.get(int(ev["catalog_id"])) if args.headline_tracks else None
                if suite.in_edition(ev) and ev["dataset"] in want and (head is None or ev["track"] == head):
                    groups[(ev["dataset"], str(ev["group_id"]))].append(line)
    missing = want - {d for d, _ in groups}
    if missing:
        raise SystemExit(f"no rows for: {sorted(missing)}")
    kept = collections.Counter()
    with gzip.open(args.out, "wt") as out:
        for (ds, gid) in sorted(groups, key=lambda k: (k[0], hashlib.sha256(k[1].encode()).hexdigest())):
            lines = groups[(ds, gid)]
            cap = caps.get(ds, args.per_dataset)
            if cap and kept[ds] + len(lines) > cap:
                continue
            kept[ds] += len(lines)
            out.writelines(lines)
    print(json.dumps({"out": args.out, "rows": sum(kept.values()), "by_dataset": dict(sorted(kept.items()))}, indent=1))


if __name__ == "__main__":
    main()
