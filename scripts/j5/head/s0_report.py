"""S0 report: compare the zero-training readout arms written by scripts/colab/phase_s0.sh and apply the rules
that were written down before the run (docs/J5_7.2B_训练实施方案_2026-11-26.md, section 2.2 and step 1).

    python scripts/j5/head/s0_report.py --dir cache/s0 --out runs/s0

Reads only the caches (numpy; the backbone is not loaded). Arm directory names:
    <split>.<layout>.<cue>.<rule>[.rev|.multi|.solo]
Every comparison is PAIRED: the same questions in both arms, difference of accuracy with a bootstrap 95% range.

Rules applied (all on questions that were never trained on; nothing is trained in S0):
    layout     twice replaces qfirst only if it is at least 1.5 points better AND the range excludes 0
    opt rule   v3 stays unless it is more than 0.5 points worse than raw
    bool names v3n (no true:/false: names) only if it is at least 1.0 point better on those questions
    two orders averaging the two option orders at inference is the default only if it gains at least 0.5 points
    gates      mean probability mass on the option codes >= 0.90, questions below 0.5 mass <= 2%, speed >= 4,000 tok/s
"""
from __future__ import annotations
import argparse, collections, json, math
from pathlib import Path

import numpy as np

NOPT = lambda n: "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11-26" if n <= 26 else "27-255"
LENB = lambda t: "<=256" if t <= 256 else "257-1K" if t <= 1024 else "1K-4K" if t <= 4096 else "4K-8K" if t <= 8192 else ">8K"


def load_arm(d: Path) -> dict:
    rows = {}
    for mp in sorted(d.glob("meta-*.jsonl")):
        z0 = np.load(d / f"z0-{mp.stem.split('-')[1]}.npy")
        for i, line in enumerate(open(mp, encoding="utf-8")):
            m = json.loads(line)
            n, perm, gold = m["n_opt"], m["perm"], m.get("gold") or []
            if not gold:
                continue
            z = z0[i, :n].astype(np.float64)
            p = np.exp(z - z.max()); p /= p.sum()
            src = np.zeros(n); src[perm] = p                         # probabilities in SOURCE option order
            pos = int(p.argmax())
            gold_pos = [perm.index(g) for g in gold]
            pg = float(sum(p[g] for g in gold_pos))
            rows[(m["rid"].split("#")[0], m["id"])] = {
                "correct": perm[pos] in gold, "pick_pos": pos, "pick_src": perm[pos], "gold_pos": min(gold_pos),
                "nll": -math.log(max(pg, 1e-12)), "conf": float(p.max()), "src": src, "gold": gold, "n_opt": n,
                "mass": m.get("marker_mass"), "qtype": m["qtype"], "set": m.get("set"), "family": m.get("family"),
                "category": (m.get("set"), m.get("category")), "kind": m.get("opt_kind") or "?", "n_tok": m.get("n_tok", 0),
                "n_q": m.get("n_q", 1), "lang": m.get("lang"), "conflict": m.get("opt_conflict")}
    info = json.load(open(d / "info.json")) if (d / "info.json").exists() else {}
    return {"rows": rows, "info": info}


def acc(rows) -> float:
    return float(np.mean([r["correct"] for r in rows])) if rows else float("nan")


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    two = [r for r in rows if r["n_opt"] == 2 and r["qtype"] != "score"]
    cats = collections.defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r["correct"])
    mass = [r["mass"] for r in rows if r["mass"] is not None]
    conf, cor = np.array([r["conf"] for r in rows]), np.array([r["correct"] for r in rows], dtype=float)
    ece = 0.0
    for lo in np.linspace(0, 1, 16)[:-1]:
        sel = (conf > lo) & (conf <= lo + 1 / 15)
        if sel.any():
            ece += sel.mean() * abs(conf[sel].mean() - cor[sel].mean())
    out = {"n": len(rows), "accuracy": acc(rows), "chance": float(np.mean([1 / r["n_opt"] for r in rows])),
           "macro_accuracy_by_task": float(np.mean([np.mean(v) for v in cats.values()])), "tasks": len(cats),
           "nll": float(np.mean([r["nll"] for r in rows])), "ece": float(ece),
           "code_mass_mean": float(np.mean(mass)) if mass else None,
           "code_mass_below_0.5": float(np.mean([m < 0.5 for m in mass])) if mass else None}
    out["lift"] = out["accuracy"] - out["chance"]
    if two:
        out["two_option"] = {"n": len(two), "picks_first": float(np.mean([r["pick_pos"] == 0 for r in two])),
                             "gold_first": float(np.mean([r["gold_pos"] == 0 for r in two])),
                             "accuracy_gold_first": acc([r for r in two if r["gold_pos"] == 0]),
                             "accuracy_gold_second": acc([r for r in two if r["gold_pos"] == 1])}
    return out


def by(rows: list[dict], key) -> dict:
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return {str(k): {"n": len(v), "accuracy": acc(v), "chance": float(np.mean([1 / r["n_opt"] for r in v])),
                     "code_mass_mean": float(np.mean([r["mass"] for r in v if r["mass"] is not None] or [float("nan")]))}
            for k, v in sorted(g.items(), key=lambda kv: -len(kv[1])) if len(v) >= 20}


def paired(a: dict, b: dict, keep=None, value=lambda r: float(r["correct"]), n_boot: int = 2000, seed: int = 0) -> dict:
    """mean(value in a) - mean(value in b) over the questions both arms have (and `keep` accepts), with a 95% range."""
    keys = [k for k in a if k in b and (keep is None or keep(a[k]))]
    if len(keys) < 20:
        return {"n": len(keys)}
    va, vb = np.array([value(a[k]) for k in keys]), np.array([value(b[k]) for k in keys])
    d = va - vb
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"n": len(keys), "a": float(va.mean()), "b": float(vb.mean()), "diff": float(d.mean()),
            "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975))}


def two_orders(a: dict, b: dict, keep=None) -> dict:
    """a = stored order, b = mirrored order of the same questions."""
    keys = [k for k in a if k in b and a[k]["qtype"] != "score" and a[k]["n_opt"] > 1 and (keep is None or keep(a[k]))]
    if len(keys) < 20:
        return {"n": len(keys)}
    avg = {}
    for k in keys:
        src = (a[k]["src"] + b[k]["src"]) / 2
        avg[k] = {**a[k], "correct": int(src.argmax()) in a[k]["gold"]}
    one = {k: a[k] for k in keys}
    return {"n": len(keys), "same_answer": float(np.mean([a[k]["pick_src"] == b[k]["pick_src"] for k in keys])),
            "accuracy_stored": acc([a[k] for k in keys]), "accuracy_mirrored": acc([b[k] for k in keys]),
            "accuracy_averaged": acc(list(avg.values())), "averaged_minus_stored": paired(avg, one)}


def pct(x, signed=False) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


def diff_line(name: str, c: dict) -> str:
    if "diff" not in c:
        return f"| {name} | {c.get('n', 0)} | – | – | – | – |"
    return f"| {name} | {c['n']:,} | {pct(c['a'])} | {pct(c['b'])} | {pct(c['diff'], True)} | {pct(c['lo'], True)} .. {pct(c['hi'], True)} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    arms = {d.name: load_arm(d) for d in sorted(Path(args.dir).iterdir()) if d.is_dir() and list(d.glob("meta-*.jsonl"))}
    R = lambda name: arms[name]["rows"] if name in arms else {}
    res = {"arms": {}, "comparisons": {}, "decisions": {}, "gates": {}}
    for name, a in arms.items():
        s = summary(list(a["rows"].values()))
        s.update({k: a["info"].get(k) for k in ("tokens_per_second", "peak_gpu_gb", "gpu", "backbone_tokens", "seconds",
                                                 "layouts_used", "layout", "cue", "opt_rule", "perm", "revision")})
        res["arms"][name] = s
    base_p, base_s = "probe.qfirst.paren.v3", "sel.qfirst.paren.v3"
    C = res["comparisons"]
    # layout
    C["layout: twice - qfirst (probe)"] = paired(R("probe.twice.paren.v3"), R(base_p))
    C["layout: twice - qfirst (held-out sel)"] = paired(R("sel.twice.paren.v3"), R(base_s))
    pooled_a = {**{("p",) + k: v for k, v in R("probe.twice.paren.v3").items()}, **{("s",) + k: v for k, v in R("sel.twice.paren.v3").items()}}
    pooled_b = {**{("p",) + k: v for k, v in R(base_p).items()}, **{("s",) + k: v for k, v in R(base_s).items()}}
    C["layout: twice - qfirst (pooled)"] = lay = paired(pooled_a, pooled_b)
    # option rule
    C["opt rule: v3 - raw (probe, all)"] = rule = paired(R(base_p), R("probe.qfirst.paren.raw"))
    for kind in ("letter", "index", "word", "mixed"):
        C[f"opt rule: v3 - raw ({kind} names)"] = paired(R(base_p), R("probe.qfirst.paren.raw"), lambda r, k=kind: r["kind"] == k)
    C["opt rule: v3 - raw (flagged letter conflicts)"] = paired(R(base_p), R("probe.qfirst.paren.raw"), lambda r: bool(r["conflict"]))
    C["bool names: v3n - v3 (true/false questions)"] = booln = paired(R("probe.qfirst.paren.v3n"), R(base_p), lambda r: r["kind"] == "bool")
    # cue
    C["cue: paren - answer_nl (probe)"] = paired(R(base_p), R("probe.qfirst.answer_nl.v3"))
    C["cue: paren - answer_nl, code mass (probe)"] = paired(R(base_p), R("probe.qfirst.answer_nl.v3"),
                                                            lambda r: r["mass"] is not None, value=lambda r: r["mass"] or 0.0)
    # multi vs solo
    C["several questions per request - one per request (dev, requests with >1 question)"] = paired(
        R("dev4.qfirst.paren.v3.multi"), R("dev4.qfirst.paren.v3.solo"), lambda r: r["n_q"] > 1)
    # option order
    orders = {"probe, all": two_orders(R(base_p), R("probe.qfirst.paren.v3.rev")),
              "probe, two options": two_orders(R(base_p), R("probe.qfirst.paren.v3.rev"), lambda r: r["n_opt"] == 2),
              "held-out sel, all": two_orders(R(base_s), R("sel.qfirst.paren.v3.rev")),
              "held-out sel, two options": two_orders(R(base_s), R("sel.qfirst.paren.v3.rev"), lambda r: r["n_opt"] == 2)}
    res["option_orders"] = orders
    # breakdowns of the baseline
    res["breakdown"] = {}
    for name in (base_p, base_s, "long.qfirst.paren.v3"):
        rows = list(R(name).values())
        if rows:
            res["breakdown"][name] = {"qtype": by(rows, lambda r: r["qtype"]), "n_options": by(rows, lambda r: NOPT(r["n_opt"])),
                                      "option_names": by(rows, lambda r: r["kind"]), "family": by(rows, lambda r: r["family"]),
                                      "set": by(rows, lambda r: r["set"]), "length": by(rows, lambda r: LENB(r["n_tok"])),
                                      "language": by(rows, lambda r: r["lang"])}
    # decisions and gates
    D = res["decisions"]
    if "diff" in lay:
        D["layout"] = "twice" if lay["diff"] >= 0.015 and lay["lo"] > 0 else "qfirst"
    if "diff" in rule:
        # the raw arm may hold only the questions v3 displays differently (--only-changed-vs): on all the others the
        # two rules are the same text, so the difference over the whole probe set is diff x (share compared)
        n_base = len(R(base_p)) or rule["n"]
        share = min(1.0, rule["n"] / n_base) if len(R("probe.qfirst.paren.raw")) < 0.9 * n_base else 1.0
        res["opt_rule_overall"] = {"questions_compared": rule["n"], "probe_questions": n_base, "share": share,
                                   "diff_on_compared": rule["diff"], "diff_over_all_probe_questions": rule["diff"] * share}
        D["opt_rule"] = "v3" if rule["diff"] * share >= -0.005 else "raw"
    if "diff" in booln:
        D["bool_names"] = "v3n" if booln["diff"] >= 0.01 else "keep (v3)"
    o2 = orders["probe, two options"].get("averaged_minus_stored", {})
    if "diff" in o2:
        D["average_two_orders_for_two_option_questions"] = bool(o2["diff"] >= 0.005)
    b = res["arms"].get(base_p) or {}
    if b.get("n"):
        speeds = [a["tokens_per_second"] for a in res["arms"].values() if a.get("tokens_per_second")]
        res["gates"] = {"code_mass_mean >= 0.90": (b["code_mass_mean"], b["code_mass_mean"] >= 0.90),
                        "share of questions with code mass < 0.5 <= 2%": (b["code_mass_below_0.5"], b["code_mass_below_0.5"] <= 0.02),
                        "speed >= 4,000 tok/s (median of the arms)": (float(np.median(speeds)) if speeds else None,
                                                                      bool(speeds) and float(np.median(speeds)) >= 4000)}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "s0_report.json", "w"), ensure_ascii=False, indent=1, default=str)

    L = ["# S0: the untrained RWKV7-G1l 7.2B, full probabilities", "",
         "| arm | questions | accuracy | chance | by task | NLL | ECE | mass on codes | mass < 0.5 | 2-opt picks first | tok/s | peak GB |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in res["arms"].items():
        if not s.get("n"):
            continue
        t = s.get("two_option") or {}
        L.append(f"| {name} | {s['n']:,} | {pct(s['accuracy'])} | {pct(s['chance'])} | {pct(s['macro_accuracy_by_task'])} | {s['nll']:.3f} | "
                 f"{pct(s['ece'])} | {pct(s['code_mass_mean'])} | {pct(s['code_mass_below_0.5'])} | {pct(t.get('picks_first'))} | "
                 f"{s.get('tokens_per_second') or '–'} | {s.get('peak_gpu_gb') or '–'} |")
    L += ["", "## Paired comparisons (a - b, percentage points, 95% range)", "", "| comparison | questions | a | b | diff | range |",
          "|---|---:|---:|---:|---:|---:|"] + [diff_line(k, v) for k, v in C.items()]
    if res.get("opt_rule_overall"):
        o = res["opt_rule_overall"]
        L += ["", f"Option rule over the whole probe set: {o['questions_compared']:,} of {o['probe_questions']:,} questions are displayed "
                  f"differently by the two rules; v3 - raw = {pct(o['diff_on_compared'], True)} points on those, "
                  f"{pct(o['diff_over_all_probe_questions'], True)} over all probe questions."]
    L += ["", "## Two option orders of the same question", "",
          "| questions | n | same answer | stored | mirrored | averaged | averaged - stored |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, o in orders.items():
        if "same_answer" in o:
            g = o["averaged_minus_stored"]
            L.append(f"| {k} | {o['n']:,} | {pct(o['same_answer'])} | {pct(o['accuracy_stored'])} | {pct(o['accuracy_mirrored'])} | "
                     f"{pct(o['accuracy_averaged'])} | {pct(g.get('diff'), True)} ({pct(g.get('lo'), True)} .. {pct(g.get('hi'), True)}) |")
    for name, br in res["breakdown"].items():
        L += ["", f"## Breakdown: {name}"]
        for dim, groups in br.items():
            L += ["", f"| {dim} | questions | accuracy | chance | lift | mass on codes |", "|---|---:|---:|---:|---:|---:|"]
            L += [f"| {k} | {g['n']:,} | {pct(g['accuracy'])} | {pct(g['chance'])} | {pct(g['accuracy'] - g['chance'], True)} | {pct(g['code_mass_mean'])} |"
                  for k, g in groups.items()]
    L += ["", "## Gates", ""] + [f"- {k}: {v[0] if v[0] is None else round(v[0], 4)} -> {'PASS' if v[1] else 'FAIL'}" for k, v in res["gates"].items()]
    L += ["", "## Decisions by the pre-registered rules", ""] + [f"- {k}: {v}" for k, v in D.items()]
    (out / "s0_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
