"""The reading of the mix test (2026-11-28; the rule is in DECISIONS of that day, written before the run).

VM only: reads the rebuilt Decision Index reasoning sample and its answers. Prints and stores NUMBERS only.

    PYTHONPATH=src:di/kit python scripts/j5/ft/mixtest_report.py --rows di/work/j5-reasoning10-n200.jsonl.gz \
        --di runs/di03-ft29 --ref main-b-e025-s930-2o --new mix-ema-2o [--also mix-raw-2o] --out runs/ft29-mixtest/mixtest_report.json

Compared: the averaged weights at the pause of the B run (`--ref`) and the averaged weights at the end of the branch
(`--new`), on the same 2,398 rows, two option orders averaged into one answer per row. The four benchmarks that did
not move in the first quarter of the B run are counted together ("weak four": MMLU-Pro, GPQA Diamond, GSM8K,
CRUXEval; 798 rows), and so are the other six.

  MOVED       the weak four have at least 40 more rows right than at the pause AND the two-sided sign test on the
              rows whose outcome changed gives p < 0.05
  NOT MOVED   at most 20 more rows right
  UNCLEAR     anything between
  damage      the mean skill of the other six is more than 2 points under the pause's (said next to the verdict)
"""
import argparse, collections, gzip, json, math

WEAK = ("MMLU-Pro", "GPQA Diamond", "GSM8K", "CRUXEval")
SHORT = {"New Yorker caption matching": "New Yorker", "BBH fixed-option tasks": "BBH"}
MOVED_ROWS, NOT_MOVED_ROWS, DAMAGE_POINTS = 40, 20, 2.0


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact binomial test of gained vs lost at 1/2."""
    n, k = gained + lost, max(gained, lost)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--di", required=True)
    ap.add_argument("--ref", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--base", default="base-2o"); ap.add_argument("--also", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in gzip.open(a.rows, "rt") if l.strip()]
    tags = [a.base, a.ref, a.new] + [t for t in a.also.split(",") if t]

    def load(tag):
        out = {}
        with open(f"{a.di}/{tag}/results.jsonl") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l); out[r["run_id"]] = (r.get("response") or {}).get("answers") or {}
        return out

    res = {t: load(t) for t in tags}
    proxy = {t: json.load(open(f"{a.di}/{t}/proxy.json")) for t in tags}
    ok = {t: {} for t in tags}                                # (run id, field) -> right
    bench_of, track_of = {}, {}
    for r in rows:
        name = SHORT.get(r["_evaluation"]["dataset"], r["_evaluation"]["dataset"])
        for f, q in r["questions"].items():
            key = (r["_evaluation"]["run_id"], f); gold = r["expected"][f]
            bench_of[key] = name; track_of[key] = r["_evaluation"]["track"]
            for t in tags:
                x = (res[t].get(key[0]) or {}).get(f) or {}
                ok[t][key] = x.get("choice") == gold
    benches = list(dict.fromkeys(bench_of.values()))

    def skill(tag, bench):                                    # the board's skill number of di_subset_score.py, in points
        v = (proxy[tag]["benchmarks"].get(bench) or {}).get("skill")
        return float("nan") if v is None else round(100 * v, 1)

    table = {}
    for b in benches:
        keys = [k for k in bench_of if bench_of[k] == b]
        row = {"rows": len(keys), **{t: sum(ok[t][k] for k in keys) for t in tags}}
        row["gained"] = sum(ok[a.new][k] and not ok[a.ref][k] for k in keys)
        row["lost"] = sum(ok[a.ref][k] and not ok[a.new][k] for k in keys)
        row["skill"] = {t: skill(t, b) for t in tags}
        table[b] = row

    def group(names):
        keys = [k for k in bench_of if bench_of[k] in names]
        g = {"rows": len(keys), **{t: sum(ok[t][k] for k in keys) for t in tags}}
        g["gained"] = sum(ok[a.new][k] and not ok[a.ref][k] for k in keys)
        g["lost"] = sum(ok[a.ref][k] and not ok[a.new][k] for k in keys)
        g["sign_test_p"] = round(sign_test(g["gained"], g["lost"]), 5)
        g["mean_skill"] = {t: round(sum(table[b]["skill"][t] for b in names) / len(names), 2) for t in tags}
        return g

    weak = group(WEAK); rest = group([b for b in benches if b not in WEAK])
    tracks = collections.defaultdict(lambda: collections.Counter())
    for k, b in bench_of.items():
        if b in ("GSM8K", "MMLU-Pro"):
            c = tracks[f"{b} / {track_of[k]}"]; c["rows"] += 1
            for t in tags:
                c[t] += ok[t][k]
    diff = weak[a.new] - weak[a.ref]
    verdict = "MOVED" if diff >= MOVED_ROWS and weak["sign_test_p"] < 0.05 else "NOT MOVED" if diff <= NOT_MOVED_ROWS else "UNCLEAR"
    damage = rest["mean_skill"][a.ref] - rest["mean_skill"][a.new] > DAMAGE_POINTS
    out = {"tags": {"untrained": a.base, "pause": a.ref, "branch": a.new, "also": tags[3:]},
           "proxy": {t: proxy[t]["reasoning_proxy"] for t in tags},
           "estimate": {t: round(7.2 + 0.82 * proxy[t]["reasoning_proxy"], 2) for t in tags},
           "benchmarks": table, "weak_four": weak, "other_six": rest, "tracks": {k: dict(v) for k, v in sorted(tracks.items())},
           "rule": {"moved_rows": MOVED_ROWS, "not_moved_rows": NOT_MOVED_ROWS, "damage_points": DAMAGE_POINTS},
           "weak_four_difference_rows": diff, "verdict": verdict, "damage_to_the_other_six": damage}
    print("[mix] right answers per benchmark (" + " | ".join(tags) + "), then gained / lost against the pause")
    for b in benches:
        r = table[b]
        print(f"[mix]   {b:13s} {r['rows']:>4} rows: " + " | ".join(f"{r[t]:>4}" for t in tags) + f"   +{r['gained']} / -{r['lost']}"
              + "   skill " + " | ".join(f"{r['skill'][t]:5.1f}" for t in tags))
    for name, g in (("weak four", weak), ("other six", rest)):
        print(f"[mix] {name}: {g['rows']} rows, right " + " | ".join(str(g[t]) for t in tags) + f" | gained {g['gained']} lost {g['lost']} "
              f"sign test p {g['sign_test_p']} | mean skill " + " | ".join(f"{g['mean_skill'][t]:.2f}" for t in tags))
    for k, v in sorted(tracks.items()):
        if k.startswith("GSM8K"):
            print(f"[mix]   {k}: {v['rows']} rows, right " + " | ".join(str(v[t]) for t in tags))
    print("[mix] proxy " + " | ".join(f"{out['proxy'][t]:.2f}" for t in tags) + " | estimate " + " | ".join(f"{out['estimate'][t]:.1f}" for t in tags))
    print(f"[mix] VERDICT {verdict}: weak four {weak[a.ref]} -> {weak[a.new]} rows right ({diff:+d}), sign test p {weak['sign_test_p']}"
          f" | other six mean skill {rest['mean_skill'][a.ref]:.2f} -> {rest['mean_skill'][a.new]:.2f}{' (DAMAGE)' if damage else ''}"
          f" | estimate {out['estimate'][a.ref]:.1f} -> {out['estimate'][a.new]:.1f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
