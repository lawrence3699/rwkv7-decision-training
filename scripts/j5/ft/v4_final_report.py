"""The reading of the FINAL model of the second full fine-tune (2026-12-02), from the files phase_v4_final.sh leaves
behind: what finalize_ft.py chose, and the looks the trial's second session had to leave out (long materials, the
mirrored option order, the raw weights, the same-skill probe), next to the trial's own checks read on the final model.

VM only: reads the rebuilt Decision Index samples and their answers. Prints and stores NUMBERS only.

    PYTHONPATH=src:di/kit python scripts/j5/ft/v4_final_report.py --run runs/ft29-main-v4 --di runs/di03-ft29 \
        --tag main-v4 --base-tag v4p-base-auto-2o --rows di/work/j5-reasoning10-n200.jsonl.gz \
        --mmlu di/work/j5-mmlupro-n1000.jsonl.gz --gates configs/j5ft/v4_pilot_gates.json --out .../final_report.json

Nothing here chooses anything: the weights were chosen by finalize_ft.py on our own dev set and held-out half 1
alone, before any of these files existed. The definitions are those of v4_pilot_report.py (same numbers, same
thresholds), so the final model reads against the trial; a missing input makes its line say so, nothing stops.
  1   MMLU-Pro, 1,000 rows: accuracy not more than `mmlu_pro_max_drop_points` under the untrained model
  3   leaderboard estimate (7.2 + 0.82 x reasoning-ten) against the untrained model, paired; and against the target
  4   unseen public-dataset tasks of held-out half 2: accuracy over tasks up by at least `gate_min_gain_points`
  L1  long materials not below the untrained model          L2  two-option questions, same answer in both orders
  L3  GPQA + GSM8K + CRUXEval rows not more than `weak_three_max_drop_rows` down
  info  the four candidates (selection score; leaderboard estimate where one was read), temperatures, option orders,
        training weights against their export, the same-skill probe (public index on the sample of all benchmarks)
"""
import argparse, gzip, json
from pathlib import Path

from v4_pilot_report import SHORT, WEAK3, answers, est, load_json, macro_acc, right

TARGET = 35.2          # the estimate the plan wanted from the full run (DECISIONS 2026-11-29)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--di", required=True)
    ap.add_argument("--tag", default="main-v4"); ap.add_argument("--base-tag", default="v4p-base-auto-2o")
    ap.add_argument("--rows", required=True); ap.add_argument("--mmlu", required=True); ap.add_argument("--gates", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    G = json.load(open(a.gates)); run, di, T, B = Path(a.run), Path(a.di), a.tag, a.base_tag
    checks, info = [], {}

    def add(no, what, value, need, ok, kind="check"):
        checks.append({"check": no, "what": what, "value": value, "needed": need, "pass": ok, "kind": kind})

    # ---- what was chosen
    fin = load_json(run / "final" / "finalize.json") or {}
    rd = load_json(run / "final" / "jev_readout.json") or {}
    chosen = fin.get("chosen")
    info["chosen"] = chosen; info["candidates"] = fin.get("candidates"); info["subsampling"] = fin.get("subsampling")
    info["two_orders"] = fin.get("two_orders"); info["orders"] = fin.get("orders"); info["temperature"] = fin.get("temperature")
    par = fin.get("parity") or (load_json(run / "parity.json") or {}).get("parity")
    info["parity"] = par
    man = load_json(run / "final" / "ft_manifest.json") or {}
    info["final_weights"] = {k: man.get(k) for k in ("which", "steps", "tokens", "progress", "averaged", "weights_sha256", "dtype")}

    # ---- 1: MMLU-Pro on 1,000 rows
    need = f"not more than {G['mmlu_pro_max_drop_points']} points down"
    mrows = [json.loads(l) for l in gzip.open(a.mmlu, "rt") if l.strip()]
    macc = {}
    for name, tag in (("untrained", f"{T}-base-auto-2o-mmlu"), ("final", f"{T}-final-2o-mmlu")):
        p = di / tag / "results.jsonl"
        if p.exists():
            ok = right(mrows, answers(p)); macc[name] = (100 * sum(ok.values()) / len(ok), len(ok), ok)
    if len(macc) == 2:
        m0, m1 = macc["untrained"], macc["final"]
        gained = sum(m1[2][k] and not m0[2][k] for k in m1[2]); lost = sum(m0[2][k] and not m1[2][k] for k in m1[2])
        add(1, f"MMLU-Pro accuracy, {m1[1]:,} rows", f"{m0[0]:.1f} -> {m1[0]:.1f} ({m1[0] - m0[0]:+.1f}; rows gained {gained}, lost {lost})",
            need, bool(m0[0] - m1[0] <= G["mmlu_pro_max_drop_points"]))
    else:
        add(1, "MMLU-Pro accuracy on 1,000 rows", f"results missing (have: {sorted(macc)})", need, None)

    # ---- 3: the estimate, paired with the untrained model; the candidates that have a reading
    rows = [json.loads(l) for l in gzip.open(a.rows, "rt") if l.strip()]
    names = {"final (two orders, shipped readout)": f"{T}-final-2o", "final (one order, shipped readout)": f"{T}-final",
             "last-raw = 100% raw": f"{T}-p100-2o", "last-ema = 100% averaged": None, "average of 70/80/90/100%": f"{T}-average-2o",
             "best (in-training)": f"{T}-best-2o"}
    e100 = sorted(di.glob(f"{T}-e100-s*-2o"))
    names["last-ema = 100% averaged"] = e100[-1].name if e100 else None
    info["estimates"] = {}
    for label, tag in names.items():
        d = load_json(run / "di" / f"{tag}__vs__{B}.json") if tag else None
        if d is not None:
            info["estimates"][label] = {"tag": tag, "estimate": round(est(d["proxy_b"]), 2), "reasoning_ten": d["proxy_b"],
                                        "difference": d["difference"], "ci95": d["ci95"],
                                        "estimate_low": round(est(d["proxy_a"] + d["ci95"][0]), 2)}
    f2 = info["estimates"].get("final (two orders, shipped readout)")
    if f2 is None:
        add(3, f"leaderboard estimate against the untrained model ({B})", "paired file missing", "95% interval of the difference above 0", None)
        add("3t", f"leaderboard estimate against the plan's target {TARGET}", "paired file missing", f">= {TARGET}", None, "info")
    else:
        add(3, f"leaderboard estimate against the untrained model ({B})",
            f"{est(f2['reasoning_ten'] - f2['difference']):.1f} -> {f2['estimate']:.1f}; reasoning-ten difference {f2['difference']:+.2f} "
            f"({f2['ci95'][0]:+.2f} .. {f2['ci95'][1]:+.2f})", "95% interval of the difference above 0", bool(f2["ci95"][0] > 0))
        add("3t", f"leaderboard estimate against the plan's target {TARGET}",
            f"{f2['estimate']:.1f} (low end of the interval {f2['estimate_low']:.1f}; the formula's own error is about 3.1)", f">= {TARGET}",
            bool(f2["estimate"] >= TARGET), "info")

    # ---- 4, L1, L2: our own splits
    base = load_json(run / "eval" / "base-auto" / "report.json")
    fgate = load_json(run / "eval" / "final-gate" / "report.json")
    flong = load_json(run / "eval" / "final-long" / "report.json")
    need = f">= +{G['gate_min_gain_points']} points"
    g0 = macro_acc(base, "gate") if base else None
    g1 = macro_acc(fgate, "gate") if fgate else None
    if g0 is None or g1 is None:
        add(4, "unseen public-dataset tasks (held-out half 2), accuracy over tasks", "reports missing", need, None)
    else:
        add(4, "unseen public-dataset tasks (held-out half 2), accuracy over tasks", f"{100 * g0:.1f} -> {100 * g1:.1f} ({100 * (g1 - g0):+.1f})",
            need, bool(100 * (g1 - g0) >= G["gate_min_gain_points"]))
    l0 = macro_acc(base, "long", "raw") if base else None
    l1 = macro_acc(flong, "long", "raw") if flong else None
    if l0 is None or l1 is None:
        add("L1", "long materials (4K-32K tokens), accuracy over tasks", "reports missing", "not below the untrained model", None, "look")
    else:
        add("L1", "long materials (4K-32K tokens), accuracy over tasks", f"{100 * l0:.1f} -> {100 * l1:.1f} ({100 * (l1 - l0):+.1f})",
            "not below the untrained model", bool(l1 >= l0), "look")
    oa = ((fgate or {}).get("splits", {}).get("gate") or {}).get("order_agreement_two_options")
    oall = ((fgate or {}).get("splits", {}).get("gate") or {}).get("order_agreement")
    if oa:
        add("L2", f"two-option questions, same answer in both orders (n {oa['n']:,})",
            f"{oa['agreement']:.3f}" + (f" (all questions {oall['agreement']:.3f})" if oall else ""),
            f">= {G['min_order_agreement']}", bool(oa["agreement"] >= G["min_order_agreement"]), "look")
    else:
        add("L2", "two-option questions, same answer in both orders", "report missing", f">= {G['min_order_agreement']}", None, "look")

    # ---- L3 and the table of rows right
    tags = [t for t in [B, f"{T}-p100-2o", names["last-ema = 100% averaged"], f"{T}-average-2o", f"{T}-best-2o", f"{T}-final-2o", f"{T}-final"]
            if t and (di / t / "results.jsonl").exists()]
    ok_rows = {t: right(rows, answers(di / t / "results.jsonl")) for t in tags}
    bench = {}
    for r in rows:
        for f in r["questions"]:
            bench[(r["_evaluation"]["run_id"], f)] = SHORT.get(r["_evaluation"]["dataset"], r["_evaluation"]["dataset"])
    bnames = list(dict.fromkeys(bench.values()))
    table = {b: {"rows": sum(1 for k in bench if bench[k] == b), **{t: sum(ok_rows[t][k] for k in bench if bench[k] == b) for t in tags}} for b in bnames}
    info["rows_right"] = {"tags": tags, "benchmarks": table}
    ft = f"{T}-final-2o"
    if B in ok_rows and ft in ok_rows:
        w0, w1 = (sum(table[b][t] for b in WEAK3 if b in table) for t in (B, ft))
        add("L3", "GPQA + GSM8K + CRUXEval, rows right", f"{w0} -> {w1} ({w1 - w0:+d})", f"not more than {G['weak_three_max_drop_rows']} rows down",
            bool(w1 - w0 >= -G["weak_three_max_drop_rows"]), "look")
    else:
        add("L3", "GPQA + GSM8K + CRUXEval, rows right", "results missing", f"not more than {G['weak_three_max_drop_rows']} rows down", None, "look")

    # ---- the same-skill probe (report only)
    panel = load_json(run / "di" / "panel_final.json")
    if panel:
        pb = panel.get("base") or {}
        info["same_skill_probe"] = {"public_index_on_sample": panel["public_index_on_sample"], "interval_95": panel.get("interval_95"),
                                    "rows": panel.get("rows"), "answered": panel.get("answered"), "untrained": pb.get("public_index_on_sample"),
                                    "difference": pb.get("difference"), "difference_interval_95": pb.get("difference_interval_95"),
                                    "areas": {k: v["skill"] for k, v in panel["areas"].items()}, "areas_untrained": pb.get("areas")}
    else:
        info["same_skill_probe"] = None

    # ---- print
    P = "[final]"
    print(f"{P} chosen weights: {chosen} ({info['final_weights']}) | option orders served: {info['orders']}")
    for n, c in (info["candidates"] or {}).items():
        print(f"{P}   candidate {n:9s} selection score {100 * c['score']:.2f} (all held-out {100 * c['score_all']:.2f}) | dev acc {c['dev_acc']:.4f} "
              f"| held-out acc {c['sel_acc']:.4f}" + ("   <- chosen" if n == chosen else ""))
    if info["two_orders"]:
        t = info["two_orders"]
        print(f"{P} two option orders on held-out half 1: {100 * t['one_order_acc']:.2f} -> {100 * t['two_orders_acc']:.2f} ({100 * t['gain']:+.2f}; "
              f"needed {100 * t['threshold']:+.2f} to serve two) -> {info['orders']}")
    if info["temperature"]:
        print(f"{P} temperatures: " + ", ".join(f"{q}: {t['form']} a={t['a']} b={t['b']}" for q, t in info["temperature"].items()))
    if isinstance(par, dict):
        print(f"{P} training weights against their export, {par['questions']} questions: mean probability difference {par['mean_abs_prob_diff']:.5f}, "
              f"{par['answers_changed']} answers changed -> {'PASS' if par['pass'] else 'FAIL'}")
    else:
        print(f"{P} training weights against their export: {par or 'not run'}")
    for ch in checks:
        mark = "info" if ch["kind"] == "info" and ch["pass"] is None else "?" if ch["pass"] is None else "ok" if ch["pass"] else ("LOOK" if ch["kind"] != "check" else "FAIL")
        print(f"{P} [{mark:4s}] {ch['check']}  {ch['what']}: {ch['value']}   (needed: {ch['needed']})")
    for label, e in info["estimates"].items():
        print(f"{P} estimate  {label:36s} {e['estimate']:.1f}  (reasoning-ten {e['reasoning_ten']:.2f}, {e['difference']:+.2f}, "
              f"{e['ci95'][0]:+.2f} .. {e['ci95'][1]:+.2f})  [{e['tag']}]")
    s = info["same_skill_probe"]
    if s:
        print(f"{P} same-skill probe (report only): public index on the sample {s['untrained']} -> {s['public_index_on_sample']} "
              f"(95% {s['interval_95']}; difference {s['difference']}, 95% {s['difference_interval_95']}); areas {s['areas_untrained']} -> {s['areas']}")
    else:
        print(f"{P} same-skill probe: no panel file")
    print(f"{P} rows right per benchmark (" + " | ".join(tags) + ")")
    for b in bnames:
        print(f"{P}   {b:13s} {table[b]['rows']:>4} rows: " + " | ".join(f"{table[b][t]:>4}" for t in tags))
    missing = [str(ch["check"]) for ch in checks if ch["pass"] is None and ch["kind"] != "info"]
    looks = [str(ch["check"]) for ch in checks if ch["pass"] is False]
    print(f"{P} SUMMARY chosen {chosen} | estimate {f2['estimate'] if f2 else None} | not passed: {', '.join(looks) or 'none'} | no reading: {', '.join(missing) or 'none'}")
    if a.out:
        json.dump({"chosen": chosen, "target_estimate": TARGET, "gates": G, "checks": checks, "info": info, "readout": rd},
                  open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
