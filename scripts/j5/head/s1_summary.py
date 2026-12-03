"""Step 2 (small-scale trial): one table over the training runs + the decisions fixed BEFORE the runs.

    python scripts/j5/head/s1_summary.py --runs runs/s1 --out runs/s1

Reads <runs>/<name>/report.json (train_cached.py) and writes summary.md, summary.json and best.txt (the run whose
output block goes on to the Decision Index sample). Everything below was written down before any block was trained
(docs/J5_7.2B_整体训练规划_2026-11-26.md, section 2.3); the units are accuracy points unless it says "composite".

  best run            highest composite on dev + held-out half 1 ("sel") among the runs trained on the full sample.
                      Half 2 ("gate") is never used to choose anything, so its numbers are the honest ones.
  seed spread         per size, |seed 0 - seed 1| of that composite; a variant "wins"/"loses" only beyond the largest.
  decision point 1    best run, half 2, accuracy averaged over tasks: trained - untrained >= 1.0 point, else STOP.
  gates               half 2 not below the untrained model; no task family (>= 200 questions, either half) more than
                      1 point down; ECE on half 2 <= 0.075; long material not below the untrained model;
                      order agreement reported against both the original rule (>= 95%) and the proposed one (higher
                      than untrained).
  learning curve      composite of dev + half 2 at 25% / 50% / 100% of the sample (= 2.5% / 5% / 10% of the corpus),
                      for the best run's size: 50 -> 100 below 0.3 => step 3 on half the corpus; 25 -> 50 also below
                      0.3 => a quarter.
  procedural tasks    dev, best run, pooled by generator family (single tasks hold a handful of questions): a family
                      with >= 200 questions that stays within 3 points of chance is cut to 200 questions per task.
"""
import argparse, collections, json, sys
from pathlib import Path

W_SEEN, W_HELD = 0.607, 0.494
SIZES = ("fold", "final", "set")


def pick(rep, split, kind, field, macro=True):
    """One number of a split's report; `macro` = averaged over tasks when the report has it, else over questions."""
    r = (rep.get("splits") or {}).get(split, {}).get(kind) or {}
    src = (r.get("macro") if macro else None) or r.get("all") or {}
    return src.get(field)


def own_composite(rep, kind):
    """0.607 * dev + 0.494 * held-out half 2, chance-corrected accuracy averaged over tasks (the long slice left out)."""
    s, h = pick(rep, "dev", kind, "cc_acc"), pick(rep, "gate", kind, "cc_acc")
    return None if s is None or h is None else W_SEEN * s + W_HELD * h


def row(name, rep):
    a = rep.get("args", {})
    kind = "final"
    sel = (rep.get("composite") or {}).get("dev+sel", {})
    out = {"run": name, "mode": a.get("mode"), "seed": a.get("seed"), "share": a.get("train_share", 1.0),
           "params": rep.get("trainable_params", 0), "train_questions": rep.get("train_questions", 0),
           "composite_sel": sel.get(kind), "composite_sel_stock": sel.get("stock"), "composite_sel_raw": sel.get("head_raw"),
           "composite_gate": own_composite(rep, kind), "composite_gate_stock": own_composite(rep, "stock"),
           "shrink": rep.get("shrink"), "stock_buckets": rep.get("stock_buckets") or [],
           "kept": (rep.get("selection") or {}).get("kept")}
    for split in ("dev", "sel", "gate", "long"):
        for k in ("stock", kind):
            out[f"{split}_{k}"] = pick(rep, split, k, "acc")
        out[f"{split}_n"] = pick(rep, split, kind, "n", macro=False)
        out[f"{split}_ece"] = pick(rep, split, kind, "ece", macro=False)
        out[f"{split}_ece_stock"] = pick(rep, split, "stock", "ece", macro=False)
        oa = (rep.get("splits") or {}).get(split, {}).get("order_agreement")
        if oa:
            out[f"{split}_agree_stock"], out[f"{split}_agree"] = oa["stock"]["agreement"], oa[kind]["agreement"]
    return out


def p(x, signed=False, scale=100.0, nd=1):
    return "—" if x is None else f"{scale * x:{'+' if signed else ''}.{nd}f}"


def d(a, b):
    return None if a is None or b is None else a - b


def families(rep, split, min_n=200):
    """[(family, n, untrained acc, trained acc)] of a split, families with at least min_n questions."""
    s = (rep.get("splits") or {}).get(split, {})
    out = []
    for fam, f in sorted((s.get("final") or {}).get("family", {}).items()):
        st = (s.get("stock") or {}).get("family", {}).get(fam) or {}
        if f.get("n", 0) >= min_n and st.get("n"):
            out.append((fam, f["n"], st["acc"], f["acc"]))
    return out


def procedural(rep, split="dev", min_n=200):
    """Procedural tasks of a split pooled by generator family: {group: {n, tasks, chance, stock, final}}."""
    cats = (rep.get("splits") or {}).get(split, {}).get("categories") or {}
    pool = collections.defaultdict(lambda: {"n": 0, "tasks": 0, "chance": 0.0, "stock": 0.0, "final": 0.0})
    for cat, f in (cats.get("final") or {}).items():
        if not cat.startswith("procedural"):
            continue
        st = (cats.get("stock") or {}).get(cat) or f
        for g in ("/".join(cat.split("/")[:2]), "procedural (all)"):
            q = pool[g]; q["n"] += f["n"]; q["tasks"] += 1
            q["chance"] += f["n"] * f["chance"]; q["final"] += f["n"] * f["acc"]; q["stock"] += f["n"] * st["acc"]
    out = {}
    for g, q in sorted(pool.items()):
        out[g] = {"n": q["n"], "tasks": q["tasks"], **{k: q[k] / q["n"] for k in ("chance", "stock", "final")},
                  "enough": q["n"] >= min_n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = Path(a.runs); out = Path(a.out or a.runs)
    reps = {f.parent.name: json.load(open(f)) for f in sorted(runs.glob("*/report.json"))}
    if not reps:
        sys.exit(f"no report.json under {runs}")
    rows = {n: row(n, r) for n, r in reps.items()}
    L, dec = [], {}
    add = L.append

    # ------------------------------------------------------------------ table
    add("# Step 2: output blocks trained on stored features\n")
    add("Accuracy is averaged over tasks (tasks with >= 20 questions). `sel` = held-out half 1 (used to choose), "
        "`gate` = held-out half 2 (never used to choose). Composite = 0.607 x dev + 0.494 x held-out, chance-corrected.\n")
    add("| run | params | train q | composite dev+sel | dev+gate | dev acc | sel acc | gate acc | long acc | ECE gate | same answer after reordering (sel) | shrink | back to untrained |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    stock = next(iter(rows.values()))
    add(f"| *untrained* | 0 | 0 | {p(stock['composite_sel_stock'], nd=2)} | {p(stock['composite_gate_stock'], nd=2)} | {p(stock['dev_stock'])} | "
        f"{p(stock['sel_stock'])} | {p(stock['gate_stock'])} | {p(stock['long_stock'])} | {p(stock['gate_ece_stock'], scale=1, nd=3)} | "
        f"{p(stock.get('sel_agree_stock'))} | | |")
    for n, r in sorted(rows.items(), key=lambda kv: -(kv[1]["composite_sel"] or -9)):
        if r["mode"] == "zero":
            continue
        add(f"| {n} | {r['params']:,} | {r['train_questions']:,} | {p(r['composite_sel'], nd=2)} | {p(r['composite_gate'], nd=2)} | "
            f"{p(r['dev_final'])} | {p(r['sel_final'])} | {p(r['gate_final'])} | {p(r['long_final'])} | {p(r['gate_ece'], scale=1, nd=3)} | "
            f"{p(r.get('sel_agree'))} | {r['shrink']} | {', '.join(r['stock_buckets']) or '—'} |")

    # ------------------------------------------------------------------ seeds, best run
    spread = {}
    for m in SIZES:
        s0, s1 = rows.get(f"{m}-s0"), rows.get(f"{m}-s1")
        if s0 and s1 and s0["composite_sel"] is not None and s1["composite_sel"] is not None:
            spread[m] = abs(s0["composite_sel"] - s1["composite_sel"])
    sigma = max(spread.values()) if spread else None
    cands = {n: r for n, r in rows.items() if r["mode"] != "zero" and r["share"] >= 1.0 and r["composite_sel"] is not None}
    add("\n## Decisions (rules fixed before training)\n")
    add("Seed spread of the composite (dev+sel): " + (", ".join(f"{m} {p(v, nd=2)}" for m, v in spread.items()) or "not available")
        + (f"; largest {p(sigma, nd=2)}." if sigma is not None else "."))
    if not cands:
        add("\nNo trained run with a composite: nothing to decide.")
        (out / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); sys.exit(1)
    best = max(cands, key=lambda n: cands[n]["composite_sel"]); b, rb = rows[best], reps[best]
    dec.update(best=best, seed_spread=spread, sigma=sigma)
    add(f"\n**Best run: `{best}`** ({b['mode']}, {b['params']:,} parameters), composite dev+sel {p(b['composite_sel'], nd=2)} "
        f"against {p(b['composite_sel_stock'], nd=2)} untrained.")

    # ------------------------------------------------------------------ decision point 1 and the gates
    gain = d(b["gate_final"], b["gate_stock"]); gain_sel = d(b["sel_final"], b["sel_stock"]); gain_dev = d(b["dev_final"], b["dev_stock"])
    dp1 = gain is not None and gain >= 0.01
    dec["decision_point_1"] = {"gate_gain": gain, "sel_gain": gain_sel, "dev_gain": gain_dev, "continue": bool(dp1)}
    add(f"\n**Decision point 1 (unseen tasks, half 2): {p(b['gate_stock'])} -> {p(b['gate_final'])} = {p(gain, True)} points "
        f"(needs +1.0): {'CONTINUE' if dp1 else 'STOP and report'}.** Half 1: {p(gain_sel, True)}. Seen tasks (dev): {p(gain_dev, True)}.")
    gates = {}
    gates["unseen tasks not below untrained"] = (gain is not None and gain >= 0, f"{p(gain, True)} points on half 2")
    down = [(s, fam, n, d(f, st)) for s in ("sel", "gate") for fam, n, st, f in families(rb, s) if f - st < -0.01]
    gates["no task family more than 1 point down"] = (not down, "; ".join(f"{s}/{fam} {p(x, True)} (n {n:,})" for s, fam, n, x in down) or "none")
    gates["ECE on half 2 <= 0.075"] = (b["gate_ece"] is not None and b["gate_ece"] <= 0.075,
                                       f"{p(b['gate_ece'], scale=1, nd=3)} (untrained {p(b['gate_ece_stock'], scale=1, nd=3)}; "
                                       f"half 1 {p(b['sel_ece'], scale=1, nd=3)}, dev {p(b['dev_ece'], scale=1, nd=3)})")
    lg = d(b["long_final"], b["long_stock"])
    gates["long material not below untrained"] = (lg is not None and lg >= 0, f"{p(b['long_stock'])} -> {p(b['long_final'])} "
                                                  f"({p(lg, True)}; n {b['long_n'] or 0:,}, by question: {p(d(pick(rb, 'long', 'final', 'acc', False), pick(rb, 'long', 'stock', 'acc', False)), True)})")
    ag = [(s, b.get(f"{s}_agree_stock"), b.get(f"{s}_agree")) for s in ("dev", "sel") if b.get(f"{s}_agree") is not None]
    gates["order agreement >= 95% (original rule)"] = (bool(ag) and all(x >= 0.95 for _, _, x in ag),
                                                       "; ".join(f"{s} {p(x0)} -> {p(x)}" for s, x0, x in ag) or "not measured")
    gates["order agreement above untrained (proposed rule)"] = (bool(ag) and all(x > x0 for _, x0, x in ag), "same numbers")
    dec["gates"] = {k: {"pass": bool(v[0]), "detail": v[1]} for k, v in gates.items()}
    add("\n| gate | result | detail |\n|---|---|---|")
    for k, (ok, detail) in gates.items():
        add(f"| {k} | {'pass' if ok else '**FAIL**'} | {detail} |")
    add("\nTask families of the best run (accuracy by question, untrained -> trained):\n")
    add("| split | family | n | untrained | trained | change |\n|---|---|---:|---:|---:|---:|")
    for s in ("sel", "gate"):
        for fam, n, st, f in families(rb, s):
            add(f"| {s} | {fam} | {n:,} | {p(st)} | {p(f)} | {p(f - st, True)} |")

    # ------------------------------------------------------------------ learning curve
    add("\n## Learning curve (composite dev + half 2; shares of the 1/10 sample = 2.5% / 5% / 10% of the corpus)\n")
    add("| size | 25% | 50% | 100% | 25 -> 50 | 50 -> 100 |\n|---|---:|---:|---:|---:|---:|")
    curves = {}
    for m in SIZES:
        c = [rows.get(f"{m}-share25", {}).get("composite_gate"), rows.get(f"{m}-share50", {}).get("composite_gate"),
             rows.get(f"{m}-s0", {}).get("composite_gate")]
        curves[m] = c
        add(f"| {m} | {p(c[0], nd=2)} | {p(c[1], nd=2)} | {p(c[2], nd=2)} | {p(d(c[1], c[0]), True, nd=2)} | {p(d(c[2], c[1]), True, nd=2)} |")
    c = curves.get(b["mode"]) or [None] * 3
    up2, up1 = d(c[2], c[1]), d(c[1], c[0])
    if up2 is None:
        corpus = "not decidable (a run is missing)"
    elif up2 >= 0.003:
        corpus = "100% (50 -> 100 still gains 0.3 or more)"
    elif up1 is not None and up1 < 0.003:
        corpus = "25% (both steps gain less than 0.3)"
    else:
        corpus = "50% (50 -> 100 gains less than 0.3)"
    dec["learning_curve"] = {"curves": curves, "size": b["mode"], "step3_corpus": corpus}
    add(f"\n**Step 3 corpus by the rule ({b['mode']}): {corpus}.** Seed spread of this composite is about {p(sigma, nd=2)}: "
        "a difference below it is not distinguishable from noise.")

    # ------------------------------------------------------------------ variants against their base
    add("\n## Variants against the same size, seed 0\n")
    add("| variant | base | composite dev+sel | change | dev+gate change | verdict (beyond the seed spread?) |\n|---|---|---:|---:|---:|---|")
    variants = {}
    for n, r in sorted(rows.items()):
        m = r["mode"]; base = rows.get(f"{m}-s0")
        if m == "zero" or base is None or n in (f"{m}-s0", f"{m}-s1") or "share" in n:
            continue
        ds, dg = d(r["composite_sel"], base["composite_sel"]), d(r["composite_gate"], base["composite_gate"])
        verdict = "—" if ds is None or sigma is None else ("better" if ds > sigma else "worse" if ds < -sigma else "no clear difference")
        variants[n] = {"base": f"{m}-s0", "change_sel": ds, "change_gate": dg, "verdict": verdict}
        add(f"| {n} | {m}-s0 | {p(r['composite_sel'], nd=2)} | {p(ds, True, nd=2)} | {p(dg, True, nd=2)} | {verdict} |")
    dec["variants"] = variants
    pair = variants.get("final-pair100", {}).get("verdict")
    dec["pair_share_step3"] = "all questions in both orders" if pair == "better" else "two-option questions 100%, others 25% (unchanged)"
    add(f"\nPairs in step 3: {dec['pair_share_step3']}.")

    # ------------------------------------------------------------------ procedural tasks
    proc = procedural(rb)
    add("\n## Procedural tasks (dev, best run, pooled by generator family)\n")
    add("| family | tasks | n | chance | untrained | trained | trained - chance | rule |\n|---|---:|---:|---:|---:|---:|---:|---|")
    cut = []
    for g, q in proc.items():
        over = q["final"] - q["chance"]
        rule = "too few questions to decide: kept" if not q["enough"] else ("cut to 200 per task" if over < 0.03 else "kept in full")
        if q["enough"] and over < 0.03 and g != "procedural (all)":
            cut.append(g)
        add(f"| {g} | {q['tasks']} | {q['n']:,} | {p(q['chance'])} | {p(q['stock'])} | {p(q['final'])} | {p(over, True)} | {rule} |")
    if not proc:
        add("| (no procedural task in this split) | | | | | | | |")
    dec["procedural"] = {"table": proc, "cut_to_200_per_task": cut}

    dec["rows"] = rows
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(dec, open(out / "summary.json", "w"), indent=1)
    (out / "best.txt").write_text(best + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
