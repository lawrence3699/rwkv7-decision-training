"""Evaluation on the project's own splits, read straight from the request files (no feature cache).

`read_split` works with any reader that has FrozenBackbone's `read_safe` interface: the trainable path
(j5ft.model.TrainableRwkv: fp32 master weights under autocast, used while training) or the frozen path
(j5head.backbone.FrozenBackbone on a bf16 model: what a release answers with). It returns the arrays of
j5head.evalkit (`Z`, `G`, `M`, `metas`), so reports, the composite score, temperatures and order agreement are the
ones of the frozen-backbone work and the numbers stay comparable.

Which split does what (unchanged): dev (seen sources) + sel (held-out half 1) choose a checkpoint; cal fits the
temperatures; gate (held-out half 2) and long are reported only.
"""
from __future__ import annotations
import json

import numpy as np

from j5head.evalkit import (N_CODES, bootstrap_gain, category_table, composite, fit_temperatures, macro, order_agreement,
                            per_category, probabilities, report)
from j5head.layout import Question, anchor_last, render_request
from j5head.metrics import chance_corrected, softmax, summarize

from .data import batches, is_solo, split_request

PUBLIC_SETS = ("base", "decision-mix-large", "lemon-mix")           # tasks that come from public datasets
OWN_SETS = ("procedural-choices", "procedural-typed", "jev-distill-v3")   # tasks written by our generators / Jev scenes
META_KEYS = ("id", "set", "family", "category", "upstream", "lang", "qtype", "gold", "weight", "opt_kind", "opt_conflict")


def read_split(reader, enc, codes: list[str], path: str, every: int = 1, solo_share: float = 1.0, perm: str = "stored",
               layout: str = "qfirst", cue: str = "paren", opt_rule: str = "v3", max_tokens: int | None = 34304,
               max_pre_tokens: int = 40000, max_ans_tokens: int = 16000, max_seqs: int = 256, chunk: int = 4000,
               limit: int = 0) -> dict:
    """Every `every`-th request of a split, read once. perm: stored = the corpus's option order, reverse = its
    mirror. Returns {"Z" [N, 255], "G" (gold distribution, no smoothing), "M" (mask), "metas", "tokens"}."""
    Z, G, M, metas, tokens = [], [], [], [], 0

    def flush(items):
        nonlocal tokens
        for batch in batches(items, max_pre_tokens, max_ans_tokens, max_seqs):
            feats, _ = reader.read_safe([it[1] for it in batch], want=("code_logits",), max_ans_tokens=max_ans_tokens,
                                        max_seqs=max_seqs)
            tokens += sum(it[1].n_tokens_forked for it in batch)
            for ft in feats:
                unit, rr = batch[ft.req]; q = unit["questions"][ft.q]; a = rr.answers[ft.q]
                z = np.full(N_CODES, -1e4, dtype=np.float32); g = np.zeros(N_CODES, dtype=np.float32)
                m = np.zeros(N_CODES, dtype=bool)
                z[:ft.n_opt] = ft.code_logits[:ft.n_opt].float().numpy(); m[:ft.n_opt] = True
                inv = {src: p for p, src in enumerate(a.perm)}
                for gi in q.get("gold") or []:
                    g[inv[gi]] = 1.0 / len(q["gold"])
                Z.append(z); G.append(g); M.append(m)
                metas.append({**{k: q.get(k) for k in META_KEYS}, "rid": unit["rid"], "n_opt": ft.n_opt, "perm": a.perm,
                              "marker_mass": ft.marker_mass, "n_tok": len(rr.preamble) + len(a.ids),
                              "n_q": len(unit["questions"]), "solo": len(unit["questions"]) == 1, "layout": rr.layout,
                              "over_limit": rr.over_limit})

    items = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if line_no % every:
                continue
            req = json.loads(line)
            for rid, qd in split_request(req, is_solo(req["rid"], solo_share)):
                keep = [q for q in qd if len(q["options"]) <= len(codes)]
                if not keep:
                    continue
                qs = []
                for q in keep:
                    if q["qtype"] == "score":
                        p = list(range(len(q["options"])))
                    else:
                        p = anchor_last(q["options"], q["perm"] if perm == "stored" else q["perm"][::-1])
                    qs.append(Question(q["ins"], q["options"], p, ordered=q["qtype"] == "score"))
                items.append(({"rid": rid, "questions": keep},
                              render_request(req["state"], qs, codes, enc, layout, cue, max_tokens, opt_rule)))
            if len(items) >= chunk:
                flush(items); items = []
            if limit and len(metas) >= limit:
                break
    flush(items)
    return {"Z": np.stack(Z), "G": np.stack(G), "M": np.stack(M), "metas": metas, "tokens": tokens}


def subset(e: dict, keep) -> dict:
    """The questions of an evaluation set for which keep(meta) holds."""
    idx = [i for i, m in enumerate(e["metas"]) if keep(m)]
    return {**e, "Z": e["Z"][idx], "G": e["G"][idx], "M": e["M"][idx], "metas": [e["metas"][i] for i in idx]}


def quick(e: dict) -> dict:
    """{"all", "macro"} of one evaluation set at temperature 1."""
    P = softmax(e["Z"], e["M"]); r = {"all": summarize(P, e["G"], e["M"])}
    if r["all"].get("n"):
        r["all"]["cc_acc"] = chance_corrected(r["all"]["acc"], r["all"]["chance"])
    mac = macro(P, e["G"], e["M"], e["metas"])
    if mac:
        r["macro"] = mac
    return r


def selection_score(dev: dict, sel: dict) -> dict:
    """What a checkpoint is chosen on. `score` = 0.607 x dev + 0.494 x the PUBLIC-dataset tasks of the held-out
    half 1, chance-corrected accuracy averaged over tasks (the Decision Index mix of same-skills and new-domains);
    the macro NLL breaks ties. Held-out tasks written by our own generators are left out of the score: the
    frozen-backbone trial gained 9 points on those and 0.8 on the public ones. `score_all` (all held-out tasks) is
    reported next to it."""
    d, s_pub, s_all = quick(dev), quick(subset(sel, lambda m: m["set"] in PUBLIC_SETS)), quick(sel)
    score, neg_nll = composite([d], [s_pub])
    return {"score": score, "neg_nll": neg_nll, "score_all": composite([d], [s_all])[0],
            "dev_cc": (d.get("macro") or d["all"]).get("cc_acc"), "sel_public_cc": (s_pub.get("macro") or s_pub["all"]).get("cc_acc"),
            "sel_all_cc": (s_all.get("macro") or s_all["all"]).get("cc_acc"), "dev_acc": d["all"].get("acc"),
            "sel_acc": s_all["all"].get("acc"), "dev_nll": d["all"].get("nll")}


def full_report(ev: dict, temps: dict | None = None) -> dict:
    """ev = {name: {"role", "Z", "G", "M", "metas", optional "rev": the same questions in mirrored order}}.
    Per split: the evalkit report (raw and, with `temps`, calibrated), its public / own halves, the per-task table
    and the order agreement."""
    def rep(x: dict, t: dict | None = None) -> dict:
        return report(x["Z"], x["G"], x["M"], x["metas"], t) if x["metas"] else {"all": {"n": 0}}

    out = {}
    for name, e in ev.items():
        r = {"role": e["role"], "raw": rep(e), "public": rep(subset(e, lambda m: m["set"] in PUBLIC_SETS)),
             "own": rep(subset(e, lambda m: m["set"] in OWN_SETS)),
             "categories": category_table(softmax(e["Z"], e["M"]), e["G"], e["M"], e["metas"]),
             "per_category_cc": per_category(softmax(e["Z"], e["M"]), e["G"], e["M"], e["metas"])}
        if temps:
            r["calibrated"] = rep(e, temps)
        if e.get("rev") is not None:
            v = e["rev"]
            r["order_agreement"] = order_agreement(e["Z"], e["M"], e["metas"], v["Z"], v["M"], v["metas"])
            two = lambda x: subset(x, lambda m: m["n_opt"] == 2)                    # noqa: E731
            a, b = two(e), two(v)
            r["order_agreement_two_options"] = order_agreement(a["Z"], a["M"], a["metas"], b["Z"], b["M"], b["metas"])
        out[name] = r
    return out


def two_order_average(e: dict) -> dict:
    """The set read in both option orders, probabilities averaged in SOURCE order and written back in the first
    order's display order (as log-probabilities): what `orders=given,reverse` serves."""
    v = e["rev"]
    by = {(str(m.get("rid")), m["id"]): j for j, m in enumerate(v["metas"])}
    Z = e["Z"].copy()
    Pa, Pb = softmax(e["Z"], e["M"]), softmax(v["Z"], v["M"])
    for i, m in enumerate(e["metas"]):
        j = by.get((str(m.get("rid")), m["id"]))
        if j is None:
            continue
        k = m["n_opt"]; src = np.zeros(k)
        for pos, s in enumerate(v["metas"][j]["perm"]):
            src[s] = Pb[j, pos]
        avg = 0.5 * (Pa[i, :k] + np.array([src[s] for s in m["perm"]]))
        Z[i, :k] = np.log(np.clip(avg, 1e-12, 1.0))
    return {**e, "Z": Z}


def compare(base: dict, new: dict, seen: tuple[str, ...] = ("dev",), held: tuple[str, ...] = ("gate",), seed: int = 0) -> dict:
    """Paired comparison of two full reports on the same splits (bootstrap over tasks, evalkit.bootstrap_gain)."""
    merged = lambda rep, names: {f"{n}/{k}": v for n in names if n in rep for k, v in rep[n]["per_category_cc"].items()}   # noqa: E731
    return bootstrap_gain(merged(new, seen), merged(base, seen), merged(new, held), merged(base, held), seed=seed)


__all__ = ["read_split", "subset", "quick", "selection_score", "full_report", "two_order_average", "compare",
           "fit_temperatures", "probabilities", "PUBLIC_SETS", "OWN_SETS"]
