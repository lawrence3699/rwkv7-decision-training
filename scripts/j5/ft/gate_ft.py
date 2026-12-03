"""The pre-registered checks of a full fine-tune against the UNTRAINED model, from files written by eval_ft.py and by
the Decision Index sample runs (docs/J5_2.9B_全量微调实施方案_2026-11-27.md section 4; DECISIONS.md 2026-11-27).

    python scripts/j5/ft/gate_ft.py --base runs/ft29-s1/base --new runs/ft29-pilot/eval/p100 \
        --di-paired runs/ft29-pilot/di/p100-2o__vs__base-2o.json \
        --stage pilot --out runs/ft29-pilot/gate.json

  1  leaderboard estimate (two option orders averaged): paired difference positive with a 95% interval above 0,
     AND estimate >= --min-estimate (pilot 25; main 35.2)                                    [stops the plan]
  2  unseen PUBLIC-dataset tasks (held-out half 2): accuracy averaged over tasks up by >= 3 points   [stops the plan]
  3  nothing forgotten: MMLU-Pro skill on the leaderboard sample down by <= 3 points; long-material accuracy over
     tasks not below the untrained model                                                     [look for the cause]
  4  two-option questions: same answer in both option orders >= --min-agreement (pilot 0.85; main 0.95)
                                                                                             [look for the cause]
Prints the table and the verdict; nothing is decided here that was not written down before the run.
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--new", required=True)
ap.add_argument("--di-paired", default=None, help="di_paired_bootstrap.py output, trained (b) vs untrained (a), two orders")
ap.add_argument("--di-base", default=None)
ap.add_argument("--di-new", default=None, help="proxy.json of the two runs: MMLU-Pro from these instead of the paired file")
ap.add_argument("--stage", default="pilot", choices=["pilot", "main"])
ap.add_argument("--min-estimate", type=float, default=None); ap.add_argument("--min-agreement", type=float, default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
min_est = a.min_estimate if a.min_estimate is not None else (25.0 if a.stage == "pilot" else 35.2)
min_agree = a.min_agreement if a.min_agreement is not None else (0.85 if a.stage == "pilot" else 0.95)
base, new = (json.load(open(Path(p) / "report.json")) for p in (a.base, a.new))


def macro_acc(rep, split, part="public"):
    r = (rep["splits"].get(split) or {}).get(part) or {}
    return (r.get("macro") or r.get("all") or {}).get("acc")


BOTH_ORDERS = [s for s in ("sel", "gate") if all("order_agreement_two_options" in (r["splits"].get(s) or {}) for r in (base, new))]


def agreement(rep):
    """Two-option questions of the held-out splits that BOTH reports read in both orders."""
    n = same = 0
    for split in BOTH_ORDERS:
        oa = rep["splits"][split]["order_agreement_two_options"]
        n += oa["n"]; same += oa["agreement"] * oa["n"]
    return (same / n, n) if n else (None, 0)


for split in ("gate", "long"):                              # a paired check needs the same questions in both reports
    if split in base["splits"] and split in new["splits"] and base["sets"].get(split) != new["sets"].get(split):
        raise SystemExit(f"the two reports read different parts of '{split}' (every {base['sets'].get(split)} vs every "
                         f"{new['sets'].get(split)}): evaluate both with the same --sets")


rows, hard_fail, soft_fail, missing = [], False, False, False


def add(no, name, value, need, ok, hard):
    global hard_fail, soft_fail, missing
    rows.append({"check": no, "what": name, "value": value, "needed": need, "pass": ok, "stops_the_plan": hard})
    if ok is None:
        missing = True
    elif not ok:
        hard_fail |= hard; soft_fail |= not hard


if a.di_paired:
    d = json.load(open(a.di_paired))
    est_a, est_b = 7.2 + 0.82 * d["proxy_a"], 7.2 + 0.82 * d["proxy_b"]
    ok = d["ci95"][0] > 0 and est_b >= min_est
    add(1, "leaderboard estimate, two orders (sample of the public reasoning benchmarks)",
        f"{est_a:.1f} -> {est_b:.1f}; paired difference {d['difference']:+.2f} ({d['ci95'][0]:+.2f} .. {d['ci95'][1]:+.2f})",
        f"interval above 0 and estimate >= {min_est}", bool(ok), True)
else:
    add(1, "leaderboard estimate, two orders", "no --di-paired file", f"interval above 0 and estimate >= {min_est}", None, True)

g0, g1 = macro_acc(base, "gate"), macro_acc(new, "gate")
if g0 is None or g1 is None:
    add(2, "unseen public-dataset tasks", "no held-out half 2 in a report", ">= +3.0 points", None, True)
else:
    n_tasks = ((new["splits"]["gate"]["public"].get("macro") or {}).get("categories"))
    add(2, f"unseen public-dataset tasks (held-out half 2, {n_tasks} tasks), accuracy over tasks",
        f"{100 * g0:.1f} -> {100 * g1:.1f} ({100 * (g1 - g0):+.1f})", ">= +3.0 points", bool(g1 - g0 >= 0.03), True)
    o0, o1 = macro_acc(base, "gate", "own"), macro_acc(new, "gate", "own")
    if o0 is not None and o1 is not None:
        rows.append({"check": "2b", "what": "for comparison: unseen tasks from our own generators", "value":
                     f"{100 * o0:.1f} -> {100 * o1:.1f} ({100 * (o1 - o0):+.1f})", "needed": "reported only", "pass": None,
                     "stops_the_plan": False, "info": True})

m0 = m1 = None
if a.di_base and a.di_new:
    m0, m1 = (100 * json.load(open(p))["benchmarks"]["MMLU-Pro"]["skill"] for p in (a.di_base, a.di_new))
elif a.di_paired:                                          # the paired file carries every benchmark of both runs
    mm = json.load(open(a.di_paired))["benchmarks"].get("MMLU-Pro") or {}
    m0, m1 = mm.get("a"), mm.get("b")
if m0 is None or m1 is None:
    add(3, "MMLU-Pro skill on the leaderboard sample", "no leaderboard sample files", ">= -3.0 points", None, False)
else:
    add(3, "MMLU-Pro skill on the leaderboard sample (chance-corrected, points)", f"{m0:.1f} -> {m1:.1f} ({m1 - m0:+.1f})",
        ">= -3.0 points", bool(m1 - m0 >= -3.0), False)
l0, l1 = macro_acc(base, "long", "raw"), macro_acc(new, "long", "raw")
if l0 is None or l1 is None:
    add(3, "long materials", "no long split in a report", "not below the untrained model", None, False)
else:
    add(3, "long materials (4K-32K tokens), accuracy over tasks", f"{100 * l0:.1f} -> {100 * l1:.1f} ({100 * (l1 - l0):+.1f})",
        "not below the untrained model", bool(l1 >= l0), False)

(ag0, _), (ag1, n) = agreement(base), agreement(new)
if ag1 is None:
    add(4, "two-option questions, same answer in both orders", "no reversed split in the report", f">= {min_agree:.2f}", None, False)
else:
    add(4, f"two-option questions, same answer in both orders (n {n:,})",
        f"{'?' if ag0 is None else f'{ag0:.3f}'} -> {ag1:.3f}", f">= {min_agree:.2f}", bool(ag1 >= min_agree), False)

verdict = ("STOP: a stopping check failed" if hard_fail else "INCOMPLETE: a check has no input" if missing else
           "LOOK FOR THE CAUSE before the next step: a non-stopping check failed" if soft_fail else "PASS")
for r in rows:
    mark = "info" if r.get("info") else "?" if r["pass"] is None else "ok" if r["pass"] else "FAIL"
    print(f"[{mark:4s}] {r['check']}  {r['what']}: {r['value']}   (needed: {r['needed']})")
print(f"stage {a.stage}: {verdict}")
if a.out:
    json.dump({"stage": a.stage, "verdict": verdict, "checks": rows, "base": a.base, "new": a.new}, open(a.out, "w"), indent=1, ensure_ascii=False)
