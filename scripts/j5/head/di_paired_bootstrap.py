"""Paired comparison of two runs on the same rebuilt Decision Index reasoning sample (VM only: needs the rows).

Reasoning proxy of run B minus run A with a bootstrap interval: rows are resampled within each (benchmark, track),
the same draw for both runs, so the interval is about the difference, not about either score. Scoring and chance
correction are the ones of di_subset_score.py.

    PYTHONPATH=src:di/kit python scripts/j5/head/di_paired_bootstrap.py --rows di/work/j5-reasoning10-n200.jsonl.gz \
        --a <untrained>/results.jsonl --b <trained>/results.jsonl [--n 300] [--out diff.json]
"""
import argparse, collections, gzip, json, random

from decision_index.scoring.report import compact, score

CHANCE = {57: ("MMLU-Pro", 0.1109), 25: ("GPQA Diamond", 0.25), 43: ("CRUXEval", 0.3697), 30: ("GSM8K", 0.175),
          58: ("BBH", 0.3101), 28: ("WinoGrande", 0.5), 12: ("ANLI", 0.3324), 42: ("NLI4CT", 0.486),
          40: ("iSarcasmEval", 0.2227), 64: ("New Yorker", 0.2)}
HEADLINE_TRACK = {40: "iSarcasmEval-A-En"}
PER_TRACK = {30: {"GSM8K-4choice": 0.25, "GSM8K-10choice": 0.10}}


def load(path, ids):
    res = {}
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["run_id"] in ids:
                    res[r["run_id"]] = compact(r)
    return res


def skills(strata, res):
    """{benchmark: skill} from {(catalog id, track): rows}."""
    by = collections.defaultdict(dict)
    for (cid, track), rs in strata.items():
        by[cid][track] = rs
    out = {}
    for cid, tracks in by.items():
        name, c = CHANCE[cid]
        if cid in HEADLINE_TRACK:
            rs = tracks.get(HEADLINE_TRACK[cid]) or []
            f1s = list((score(rs, res).get("positive_f1_by_field") or {}).values()) if rs else []
            v = sum(f1s) / len(f1s) if f1s else None
            out[name] = None if v is None else max(0.0, (v - c) / (1 - c))
        elif cid in PER_TRACK:
            parts = []
            for track, tc in PER_TRACK[cid].items():
                v = score(tracks[track], res).get("primary_value") if tracks.get(track) else None
                if v is not None:
                    parts.append(max(0.0, (v - tc) / (1 - tc)))
            out[name] = sum(parts) / len(parts) if len(parts) == len(PER_TRACK[cid]) else None
        else:
            v = score([r for rs in tracks.values() for r in rs], res).get("primary_value")
            out[name] = None if v is None else max(0.0, (v - c) / (1 - c))
    return out


def proxy(sk):
    vals = [v for v in sk.values() if v is not None]
    return 100 * sum(vals) / len(vals)


ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=None)
a = ap.parse_args()
rows = [json.loads(l) for l in gzip.open(a.rows, "rt") if l.strip()]
ids = {r["_evaluation"]["run_id"] for r in rows}
A, B = load(a.a, ids), load(a.b, ids)
strata = collections.defaultdict(list)
for r in rows:
    strata[(int(r["_evaluation"]["catalog_id"]), r["_evaluation"]["track"])].append(r)
sa, sb = skills(strata, A), skills(strata, B)
pa, pb = proxy(sa), proxy(sb)
rng = random.Random(a.seed)
diffs, per = [], collections.defaultdict(list)
for _ in range(a.n):
    draw = {k: [rs[rng.randrange(len(rs))] for _ in rs] for k, rs in strata.items()}
    da, db = skills(draw, A), skills(draw, B)
    diffs.append(proxy(db) - proxy(da))
    for name in da:
        if da[name] is not None and db[name] is not None:
            per[name].append(100 * (db[name] - da[name]))
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]  # noqa: E731
out = {"rows": len(rows), "answered_a": len(A), "answered_b": len(B), "proxy_a": round(pa, 2), "proxy_b": round(pb, 2),
       "difference": round(pb - pa, 2), "ci95": [round(q(diffs, 0.025), 2), round(q(diffs, 0.975), 2)],
       "share_of_resamples_b_above_a": round(sum(d > 0 for d in diffs) / len(diffs), 3), "resamples": a.n,
       "estimate_difference": round(0.82 * (pb - pa), 2),
       "benchmarks": {n: {"a": None if sa[n] is None else round(100 * sa[n], 1), "b": None if sb[n] is None else round(100 * sb[n], 1),
                          "ci95": [round(q(per[n], 0.025), 1), round(q(per[n], 0.975), 1)] if per[n] else None} for n in sa}}
print(json.dumps(out, indent=1))
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
