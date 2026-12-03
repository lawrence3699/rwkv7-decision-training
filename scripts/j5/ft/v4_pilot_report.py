"""The reading of the v4 trial run (2026-11-29): two learning rates in one session, read with the checks of
configs/j5ft/v4_pilot_gates.json, written down and agreed with the user BEFORE the Colab session, against the files
phase_v4.sh leaves behind.

VM only: reads the rebuilt Decision Index samples and their answers. Prints and stores NUMBERS only.

    PYTHONPATH=src:di/kit python scripts/j5/ft/v4_pilot_report.py --base runs/ft29-v4-pilot --arms "lo hi" --di runs/di03-ft29 \
        --tag v4p --rows di/work/j5-reasoning10-n200.jsonl.gz --mmlu di/work/j5-mmlupro-n1000.jsonl.gz \
        --gates configs/j5ft/v4_pilot_gates.json --refs "main-b-ema-s398-2o main-b-e025-s930-2o" --out .../pilot_report.json

An arm is one learning rate (gates file, `arms`); its run is <base>-<arm>, the files of both are in <base>. The
trained model of an arm is its AVERAGED weights at the end (snap/last-ema); every leaderboard-sample answer is the
average of two option orders. "Untrained" is the untouched 2.9B model read with the same rule as the trained one
(material of at most 1,024 tokens twice), so a difference is training and not the reading rule.

Per arm, the checks that decide whether the arm may go to the full run:
  1  nothing forgotten   MMLU-Pro, 1,000 rows of the rebuilt public suite: accuracy not more than
                         `mmlu_pro_max_drop_points` under the untrained model (the better of its two reading rules)
  3  better than untrained       leaderboard estimate (7.2 + 0.82 x reasoning-ten) against the untrained model:
                         paired difference, 95% interval above 0
  4  unseen tasks        public-dataset tasks of held-out half 2 (never used to choose anything): accuracy over
                         tasks up by at least `gate_min_gain_points`
  5  healthy and affordable      no refused or non-finite step, the loss falls, and the full run at the measured
                         speed costs at most `max_main_credits`
  info  2  the estimate against the first run's averaged weights at about the same amount of text (`estimate_ref`).
        Shown, not a check: either arm has moved the weights far less than the first run had there (sum of learning
        rates 0.5e-3 / 1.4e-3 against 5.2e-3), so "under the first run" would say "fewer steps", not "worse recipe".
  look  (do not stop the plan) long materials not below the untrained model; two-option questions answered the same
        in both orders at least `min_order_agreement`; the three benchmarks the first run never moved
        (GPQA, GSM8K, CRUXEval) not more than `weak_three_max_drop_rows` rows down together
  info  the same-skill probe (public index on the sample of all 37 benchmarks), raw weights, the first run's readings
The rule (agreed 2026-11-29): of the arms that pass 1, 3, 4 and 5, the one with the higher estimate goes to the full
run; when no arm passes, the plan stops. The paired difference between the two arms is printed next to it.
Verdict: PASS: arm <x> / STOP / INCOMPLETE (an input is missing and no arm passed); "look" lines are listed.
"""
import argparse, gzip, json
from pathlib import Path

WEAK3 = ("GPQA Diamond", "GSM8K", "CRUXEval")
SHORT = {"New Yorker caption matching": "New Yorker", "BBH fixed-option tasks": "BBH"}


def answers(path):
    out = {}
    with open(path) as f:
        for l in f:
            if l.strip():
                r = json.loads(l); out[r["run_id"]] = (r.get("response") or {}).get("answers") or {}
    return out


def right(rows, res):
    """{(run id, field): right} for the rows' questions; a missing answer is wrong."""
    return {(r["_evaluation"]["run_id"], f): ((res.get(r["_evaluation"]["run_id"]) or {}).get(f) or {}).get("choice") == r["expected"][f]
            for r in rows for f in r["questions"]}


def macro_acc(rep, split, part="public"):
    r = (rep["splits"].get(split) or {}).get(part) or {}
    return (r.get("macro") or r.get("all") or {}).get("acc")


def load_json(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def est(proxy):
    return 7.2 + 0.82 * proxy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directory of the files that belong to both arms; an arm's run is <base>-<arm>")
    ap.add_argument("--arms", required=True, help="the arms that trained, in the order they ran")
    ap.add_argument("--planned", default="", help="the arms that were planned (one that is missing makes the report say so)")
    ap.add_argument("--di", required=True); ap.add_argument("--tag", default="v4p")
    ap.add_argument("--rows", required=True); ap.add_argument("--mmlu", required=True); ap.add_argument("--gates", required=True)
    ap.add_argument("--refs", default=""); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    G = json.load(open(a.gates)); base_dir, di, T = Path(a.base), Path(a.di), a.tag
    arms = a.arms.split(); planned = a.planned.split() or arms
    refs = [t for t in a.refs.split() if t]
    b_tag = f"{T}-base-auto-2o"

    # shared inputs: the untrained model
    mrows = [json.loads(l) for l in gzip.open(a.mmlu, "rt") if l.strip()]
    macc = {}
    for name in ["base-auto", "base-qfirst"] + [f"{arm}-ema" for arm in arms]:
        p = di / f"{T}-{name}-2o-mmlu" / "results.jsonl"
        if p.exists():
            ok = right(mrows, answers(p)); macc[name] = (100 * sum(ok.values()) / len(ok), len(ok), ok)
    mbase = max((n for n in ("base-auto", "base-qfirst") if n in macc), key=lambda n: macc[n][0], default=None)
    own_base = load_json(base_dir / "eval" / "base-auto" / "report.json")
    rows = [json.loads(l) for l in gzip.open(a.rows, "rt") if l.strip()]
    tags = [t for t in ["base-2o", b_tag] + refs + [f"{T}-{arm}-{w}-2o" for arm in arms for w in ("ema", "raw")] if (di / t / "results.jsonl").exists()]
    ok_rows = {t: right(rows, answers(di / t / "results.jsonl")) for t in tags}
    bench = {}
    for r in rows:
        for f in r["questions"]:
            bench[(r["_evaluation"]["run_id"], f)] = SHORT.get(r["_evaluation"]["dataset"], r["_evaluation"]["dataset"])
    names = list(dict.fromkeys(bench.values()))
    table = {b: {"rows": sum(1 for k in bench if bench[k] == b), **{t: sum(ok_rows[t][k] for k in bench if bench[k] == b) for t in tags}} for b in names}

    def read_arm(arm):
        run, checks = Path(f"{a.base}-{arm}"), []

        def add(no, what, value, need, ok, kind="stops"):
            checks.append({"check": no, "what": what, "value": value, "needed": need, "pass": ok, "kind": kind})

        # 1 ------------------------------------------------------------ MMLU-Pro on 1,000 rows
        need = f"not more than {G['mmlu_pro_max_drop_points']} points down"
        if f"{arm}-ema" in macc and mbase:
            m1, m0 = macc[f"{arm}-ema"], macc[mbase]
            drop = m0[0] - m1[0]
            gained = sum(m1[2][k] and not m0[2][k] for k in m1[2]); lost = sum(m0[2][k] and not m1[2][k] for k in m1[2])
            add(1, f"MMLU-Pro accuracy, {m1[1]:,} rows (untrained: " + ", ".join(f"{n[5:]} {macc[n][0]:.1f}" for n in ("base-auto", "base-qfirst") if n in macc) + ")",
                f"{m0[0]:.1f} -> {m1[0]:.1f} ({-drop:+.1f}; rows gained {gained}, lost {lost})", need, bool(drop <= G["mmlu_pro_max_drop_points"]))
        else:
            add(1, "MMLU-Pro accuracy on 1,000 rows", "results missing", need, None)

        # 3 (and 2 as information) ------------------------------------- the estimate, paired
        estimate = None
        d = load_json(base_dir / "di" / f"{T}-{arm}-ema-2o__vs__{b_tag}.json")
        if d is None:
            add(3, f"leaderboard estimate against the untrained model ({b_tag})", "paired file missing", "95% interval of the difference above 0", None)
        else:
            estimate = est(d["proxy_b"])
            add(3, f"leaderboard estimate against the untrained model ({b_tag})",
                f"{est(d['proxy_a']):.1f} -> {est(d['proxy_b']):.1f}; reasoning-ten {d['proxy_a']:.2f} -> {d['proxy_b']:.2f}, "
                f"difference {d['difference']:+.2f} ({d['ci95'][0]:+.2f} .. {d['ci95'][1]:+.2f})",
                "95% interval of the difference above 0", bool(d["ci95"][0] > 0))
        d = load_json(base_dir / "di" / f"{T}-{arm}-ema-2o__vs__{G['estimate_ref']}.json")
        if d is not None:
            add(2, f"leaderboard estimate against the first run's averaged weights at about the same amount of text ({G['estimate_ref']})",
                f"{est(d['proxy_a']):.1f} -> {est(d['proxy_b']):.1f}; reasoning-ten difference {d['difference']:+.2f} ({d['ci95'][0]:+.2f} .. {d['ci95'][1]:+.2f})",
                "shown only", None, "info")

        # 4 ------------------------------------------------------------ unseen tasks of our own splits
        new = load_json(run / "eval" / "ema" / "report.json")
        g0 = g1 = None
        if own_base and new:
            g0, g1 = macro_acc(own_base, "gate"), macro_acc(new, "gate")
        if g0 is None or g1 is None:
            add(4, "unseen public-dataset tasks (held-out half 2), accuracy over tasks", "reports missing", f">= +{G['gate_min_gain_points']} points", None)
        else:
            add(4, "unseen public-dataset tasks (held-out half 2), accuracy over tasks", f"{100 * g0:.1f} -> {100 * g1:.1f} ({100 * (g1 - g0):+.1f})",
                f">= +{G['gate_min_gain_points']} points", bool(100 * (g1 - g0) >= G["gate_min_gain_points"]))

        # 5 ------------------------------------------------------------ the training itself and what the full run would cost
        rep = load_json(run / "report.json")
        log = [json.loads(l) for l in open(run / "train_log.jsonl")] if (run / "train_log.jsonl").exists() else []
        peak_lr = max((l["lr"] for l in log), default=None)
        if rep is None or not log:
            add(5, "training health and cost of the full run", "no training report", "see the gates file", None)
        else:
            c = rep["counters"]
            hours = G["main_tokens"] / max(1.0, rep["tokens_per_hour"])
            credits = hours * G["credits_per_hour"] * G["main_overhead_factor"] + G["main_overhead_credits"]
            healthy = rep["status"] == "done" and not c["bad_steps"] and not c.get("nonfinite_batches", 0) and log[-1]["loss"] < log[0]["loss"]
            add(5, "training health and cost of the full run",
                f"status {rep['status']}, bad steps {c['bad_steps']}, out-of-memory skips {c['skipped_oom']}, loss {log[0]['loss']:.3f} -> {log[-1]['loss']:.3f}, "
                f"{rep['tokens_per_hour'] / 1e6:.2f}M tokens/hour, peak {rep['peak_gpu_gb']} GB -> full run {hours:.1f} h, about {credits:.0f} credits",
                f"no bad step, the loss falls, full run <= {G['max_main_credits']} credits", bool(healthy and credits <= G["max_main_credits"]))

        # look --------------------------------------------------------- do not stop the plan
        if own_base and new:
            l0, l1 = macro_acc(own_base, "long", "raw"), macro_acc(new, "long", "raw")
            if l0 is not None and l1 is not None:
                add("L1", "long materials (4K-32K tokens), accuracy over tasks", f"{100 * l0:.1f} -> {100 * l1:.1f} ({100 * (l1 - l0):+.1f})",
                    "not below the untrained model", bool(l1 >= l0), "look")
            oa = (new["splits"].get("gate") or {}).get("order_agreement_two_options")
            if oa:
                add("L2", f"two-option questions, same answer in both orders (n {oa['n']:,})", f"{oa['agreement']:.3f}",
                    f">= {G['min_order_agreement']}", bool(oa["agreement"] >= G["min_order_agreement"]), "look")
        n_tag = f"{T}-{arm}-ema-2o"
        if b_tag in ok_rows and n_tag in ok_rows:
            w0, w1 = (sum(table[b][t] for b in WEAK3 if b in table) for t in (b_tag, n_tag))
            add("L3", "GPQA + GSM8K + CRUXEval, rows right (the benchmarks the first run never moved)", f"{w0} -> {w1} ({w1 - w0:+d})",
                f"not more than {G['weak_three_max_drop_rows']} rows down", bool(w1 - w0 >= -G["weak_three_max_drop_rows"]), "look")

        stops = [ch["pass"] for ch in checks if ch["kind"] == "stops"]
        passes = None if any(s is None for s in stops) and not any(s is False for s in stops) else all(stops)
        panel = load_json(base_dir / "di" / f"panel_{arm}.json")
        probe = None
        if panel:
            pb = panel.get("base") or {}
            probe = {"public_index_on_sample": panel["public_index_on_sample"], "interval_95": panel.get("interval_95"),
                     "untrained": pb.get("public_index_on_sample"), "difference": pb.get("difference"),
                     "difference_interval_95": pb.get("difference_interval_95"),
                     "areas": {k: v["skill"] for k, v in panel["areas"].items()}, "areas_untrained": pb.get("areas")}
        return {"lr": (G.get("arms") or {}).get(arm), "peak_lr_in_log": peak_lr, "checks": checks, "passes": passes, "estimate": estimate,
                "mmlu_pro": macc[f"{arm}-ema"][0] if f"{arm}-ema" in macc else None, "same_skill_probe": probe}

    out = {arm: read_arm(arm) for arm in arms}
    absent = [arm for arm in planned if arm not in arms]

    # between the arms ------------------------------------------------- the same rows, paired
    between = None
    if len(arms) >= 2:
        d = load_json(base_dir / "di" / f"{T}-{arms[1]}-ema-2o__vs__{T}-{arms[0]}-ema-2o.json")
        if d is not None:
            between = {"a": arms[0], "b": arms[1], "estimate_a": round(est(d["proxy_a"]), 2), "estimate_b": round(est(d["proxy_b"]), 2),
                       "reasoning_ten_difference": d["difference"], "ci95": d["ci95"], "separated": bool(d["ci95"][0] > 0 or d["ci95"][1] < 0)}

    # the rule ----------------------------------------------------------
    passed = [arm for arm in arms if out[arm]["passes"] is True]
    unknown = [arm for arm in arms if out[arm]["passes"] is None] + absent
    pick = max(passed, key=lambda arm: out[arm]["estimate"]) if passed else None
    if pick:
        verdict = f"PASS: arm {pick} (lr {out[pick]['lr']}) goes to the full run"
        if len(passed) > 1 and between and not between["separated"]:
            verdict += " | the two arms are NOT separated on the estimate (the interval of their difference holds 0): higher point estimate taken, as agreed"
        if unknown:
            verdict += f" | no complete reading of: {', '.join(unknown)}"
    elif unknown:
        verdict = f"INCOMPLETE: no arm passed and there is no complete reading of: {', '.join(unknown)}"
    else:
        verdict = "STOP: no learning rate passed every check"

    info = {"estimates": {}, "rows_right": {"tags": tags, "benchmarks": table}}
    for t in tags:
        p = load_json(di / t / "proxy.json")
        if p and "reasoning_proxy" in p:
            info["estimates"][t] = round(est(p["reasoning_proxy"]), 2)

    for arm in arms:
        r = out[arm]
        print(f"[v4] ---- arm {arm}: lr {r['lr']} (peak in the log {r['peak_lr_in_log']:.2e})" if r["peak_lr_in_log"] else f"[v4] ---- arm {arm}: lr {r['lr']}")
        for ch in r["checks"]:
            mark = "info" if ch["kind"] == "info" else "?" if ch["pass"] is None else "ok" if ch["pass"] else ("FAIL" if ch["kind"] == "stops" else "LOOK")
            print(f"[v4] [{mark:4s}] {arm} {ch['check']}  {ch['what']}: {ch['value']}   (needed: {ch['needed']})")
        s = r["same_skill_probe"]
        if s:
            print(f"[v4] [info] {arm} same-skill probe (report only): public index on the sample {s['untrained']} -> {s['public_index_on_sample']} "
                  f"(difference {s['difference']}, 95% {s['difference_interval_95']}); areas {s['areas_untrained']} -> {s['areas']}")
        looks = [str(ch["check"]) for ch in r["checks"] if ch["kind"] == "look" and ch["pass"] is False]
        print(f"[v4] arm {arm}: {'passes 1, 3, 4, 5' if r['passes'] else 'does NOT pass' if r['passes'] is False else 'incomplete'}"
              + (f" | look at: {', '.join(looks)}" if looks else ""))
    for arm in absent:
        print(f"[v4] ---- arm {arm}: planned, but its training did not finish: no reading")
    if between:
        print(f"[v4] between the arms, same rows: estimate {between['a']} {between['estimate_a']:.1f} vs {between['b']} {between['estimate_b']:.1f}; "
              f"reasoning-ten difference {between['reasoning_ten_difference']:+.2f} ({between['ci95'][0]:+.2f} .. {between['ci95'][1]:+.2f})"
              + ("" if between["separated"] else "  -> not separated"))
    print("[v4] rows right per benchmark (" + " | ".join(tags) + ")")
    for b in names:
        print(f"[v4]   {b:13s} {table[b]['rows']:>4} rows: " + " | ".join(f"{table[b][t]:>4}" for t in tags))
    print("[v4] estimates: " + "   ".join(f"{t} {v:.1f}" for t, v in info["estimates"].items()))
    print(f"[v4] VERDICT {verdict}")
    if a.out:
        json.dump({"verdict": verdict, "recommended_arm": pick, "gates": G, "arms": out, "arms_without_training": absent, "between_arms": between,
                   "info": info}, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
