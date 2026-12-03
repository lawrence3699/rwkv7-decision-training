"""Batching of cached features, prediction, calibration and reporting: shared by the cached and the online trainer.

Which split does what (they never overlap; see data/pool-j5/head-corpus-v2/manifest.json):
    dev (seen sources)        checkpoint selection, together with
    sel (held-out, half 1)    checkpoint selection + how far to trust the head (shrink, per-bucket fallback)
    cal                       temperatures, fitted on one half and accepted only if they help on the other half
    gate (held-out, half 2)   reported only: nothing is ever chosen on it
"""
from __future__ import annotations
import collections
from pathlib import Path

import numpy as np
import torch

from .cache import Cache
from .heads import QTYPES, targets_from
from .layout import text_hash
from .metrics import chance_corrected, fit_temperature, nll_at, softmax, summarize, temperature

N_CODES = 255
W_SEEN, W_HELD = 0.607, 0.494          # Decision Index Full ~ 0.607 * same-skills + 0.494 * new-domains + 0.43
SHRINKS = (0.0, 0.25, 0.5, 0.75, 1.0)


def bucket(n: int) -> str:
    return "2" if n <= 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11-26" if n <= 26 else "27-255"


def length_bucket(n_tok: int) -> str:
    return "<1K" if n_tok < 1024 else "1-4K" if n_tok < 4096 else "4-16K" if n_tok < 16384 else ">=16K"


def collate(cache: Cache, idx, use_opts: bool, device, smoothing: float = 0.05, need_final: bool = True):
    items = [cache.get(i) for i in idx]
    K = max(it["meta"]["n_opt"] for it in items)
    B = len(items)
    z0 = torch.full((B, K), -1e4); mask = torch.zeros((B, K), dtype=torch.bool)
    final = None
    if need_final and items[0]["final"] is not None:
        final = torch.from_numpy(np.stack([it["final"] for it in items]).astype(np.float32))
    opts = None
    if use_opts:
        To, C = items[0]["opts"].shape[1:]
        opts = torch.zeros((B, K, To, C))
    for b, it in enumerate(items):
        n = it["meta"]["n_opt"]
        z0[b, :n] = torch.from_numpy(np.array(it["z0"][:n], dtype=np.float32)); mask[b, :n] = True   # copies: shards are read-only maps
        if use_opts:
            opts[b, :n] = torch.from_numpy(np.array(it["opts"], dtype=np.float32))
    metas = [it["meta"] for it in items]
    hard, soft = targets_from([m["gold"] or [] for m in metas], [m.get("soft") for m in metas],
                              [m["perm"] for m in metas], K, smoothing)
    qtype = torch.tensor([QTYPES[m["qtype"]] for m in metas])
    weight = torch.tensor([float(m.get("weight") or 1.0) for m in metas])
    mv = lambda x: None if x is None else x.to(device)
    return mv(z0), mv(final), mv(qtype), mv(mask), mv(opts), mv(hard), mv(soft), mv(weight), metas


@torch.no_grad()
def predict(model, cache: Cache, use_opts: bool, device, bs: int = 512, max_cells: int = 16384):
    """Logits [N,255], gold distribution without smoothing [N,255], mask [N,255]; rows in cache order.
    `model=None` is the stock readout. A batch holds at most `bs` questions and `max_cells` padded option slots."""
    order = sorted(range(len(cache)), key=lambda i: cache.meta[i]["n_opt"])
    Z = np.full((len(cache), N_CODES), -1e4, dtype=np.float32); G = np.zeros((len(cache), N_CODES), dtype=np.float32)
    M = np.zeros((len(cache), N_CODES), dtype=bool)
    s = 0
    while s < len(order):
        e = s + 1                                            # sorted by option count: the last row is the widest
        while e < len(order) and e - s < bs and (e - s + 1) * cache.meta[order[e]]["n_opt"] <= max_cells:
            e += 1
        idx = order[s:e]; s = e
        z0, final, qtype, mask, opts, _, _, _, metas = collate(cache, idx, use_opts and model is not None, device,
                                                               need_final=model is not None)
        logits = z0 if model is None else model(z0, final, qtype, mask, opts)
        K = logits.shape[1]
        Z[idx, :K] = logits.float().cpu().numpy(); M[idx, :K] = mask.cpu().numpy()
        for i, m in zip(idx, metas):
            inv = {src: p for p, src in enumerate(m["perm"])}
            for g in m["gold"] or []:
                G[i, inv[g]] = 1.0 / len(m["gold"])
    return Z, G, M


def probabilities(Z, M, metas, temps: dict | None = None) -> np.ndarray:
    """`temps`: {qtype: {"a":..., "b":...}} as written by fit_temperatures; missing types use T = 1."""
    qt = np.array([m["qtype"] for m in metas])
    P = np.zeros_like(Z)
    for name in QTYPES:
        sel = qt == name
        if sel.any():
            t = (temps or {}).get(name) or {}
            P[sel] = softmax(Z[sel] / temperature(t.get("a", 0.0), t.get("b", 0.0), M[sel].sum(-1))[:, None], M[sel])
    return P


def _groups(metas, key) -> dict:
    out = collections.defaultdict(list)
    for i, m in enumerate(metas):
        out[key(m)].append(i)
    return out


def macro(P, G, M, metas, min_n: int = 20) -> dict | None:
    """Mean over task categories (>= min_n questions with gold): one big category cannot dominate."""
    per = [summarize(P[v], G[v], M[v]) for v in _groups(metas, lambda m: m["category"]).values()]
    per = [s for s in per if s.get("n", 0) >= min_n]
    if not per:
        return None
    return {"categories": len(per), "acc": float(np.mean([s["acc"] for s in per])),
            "chance": float(np.mean([s["chance"] for s in per])), "nll": float(np.mean([s["nll"] for s in per])),
            "cc_acc": float(np.mean([chance_corrected(s["acc"], s["chance"]) for s in per]))}


def report(Z, G, M, metas, temps: dict | None = None) -> dict:
    P = probabilities(Z, M, metas, temps)
    out = {"all": summarize(P, G, M)}
    if out["all"].get("n"):
        out["all"]["cc_acc"] = chance_corrected(out["all"]["acc"], out["all"]["chance"])
    keys = {"qtype": lambda m: m["qtype"], "family": lambda m: m["family"], "set": lambda m: m["set"],
            "lang": lambda m: m.get("lang") or "?", "n_options": lambda m: bucket(m["n_opt"]),
            "qtype_n_options": lambda m: f"{m['qtype']}|{bucket(m['n_opt'])}",
            "length": lambda m: length_bucket(m.get("n_tok") or 0), "solo": lambda m: "solo" if m.get("solo") else "grouped"}
    for name, key in keys.items():
        out[name] = {k: summarize(P[v], G[v], M[v]) for k, v in sorted(_groups(metas, key).items())}
    mac = macro(P, G, M, metas)
    if mac:
        out["macro"] = mac
    mm = np.array([m["marker_mass"] for m in metas if m.get("marker_mass") is not None])
    if len(mm):
        out["marker_mass_mean"] = float(mm.mean()); out["marker_mass_below_0.5"] = float((mm < 0.5).mean())
    return out


def composite(seen: list[dict], held: list[dict]) -> tuple[float, float]:
    """(score, -nll): HIGHER is better. score = 0.607 * macro chance-corrected accuracy on seen-source dev sets
    + 0.494 * the same on the held-out selection sets (the Decision Index mix of same-skills and new-domains);
    without held-out sets it is the seen part alone. The macro NLL breaks ties."""
    def part(reps, field):
        vals = [(r.get("macro") or r["all"]).get(field) for r in reps if r["all"].get("n")]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    s, h = part(seen, "cc_acc"), part(held, "cc_acc")
    score = (W_SEEN * (s or 0.0) + W_HELD * h) if h is not None else (s if s is not None else float("-inf"))
    nlls = [x for x in (part(seen, "nll"), part(held, "nll")) if x is not None]
    return score, -float(np.mean(nlls)) if nlls else float("-inf")


def per_category(P, G, M, metas, min_n: int = 20) -> dict:
    """{task category: chance-corrected accuracy}, for the categories `macro` averages over."""
    out = {}
    for k, v in _groups(metas, lambda m: m["category"]).items():
        s = summarize(P[v], G[v], M[v])
        if s.get("n", 0) >= min_n:
            out[k] = chance_corrected(s["acc"], s["chance"])
    return out


def bootstrap_gain(seen_a: dict, seen_b: dict, held_a: dict | None = None, held_b: dict | None = None,
                   n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over task categories of composite(A) - composite(B), A and B being two readouts of the SAME
    questions (per_category tables). Categories are resampled with replacement, seen and held-out separately.
    The interval covers the choice of tasks only, not the training seed: report seeds next to it."""
    rng = np.random.default_rng(seed)
    def diffs(a, b):
        return np.array([a[k] - b[k] for k in sorted(set(a or {}) & set(b or {}))], dtype=np.float64)
    def boot(d):
        return d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1) if len(d) else np.zeros(n_boot)
    ds, dh = diffs(seen_a, seen_b), diffs(held_a, held_b)
    if not len(ds) and not len(dh):
        return {"seen_categories": 0, "held_categories": 0}
    ws, wh = (W_SEEN, W_HELD) if len(dh) else (1.0, 0.0)
    g = ws * boot(ds) + wh * boot(dh)
    point = ws * (ds.mean() if len(ds) else 0.0) + wh * (dh.mean() if len(dh) else 0.0)
    return {"gain": float(point), "ci95": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
            "share_of_resamples_above_zero": float((g > 0).mean()), "seen_categories": int(len(ds)),
            "held_categories": int(len(dh))}


def category_table(P, G, M, metas) -> dict:
    """{task category: {n, acc, chance}} for EVERY category with gold answers (no minimum: callers pool small ones)."""
    out = {}
    for k, v in sorted(_groups(metas, lambda m: m["category"]).items()):
        s = summarize(P[v], G[v], M[v])
        if s.get("n"):
            out[k] = {"n": int(s["n"]), "acc": round(float(s["acc"]), 5), "chance": round(float(s["chance"]), 5)}
    return out


# ---------------------------------------------------------------- how far to trust the head

def adjust(Z_head, Z_stock, metas, shrink: float = 1.0, stock_buckets=()) -> np.ndarray:
    """z = z_stock + shrink * (z_head - z_stock); questions of a (qtype | option-count) bucket listed in
    `stock_buckets` get the stock readout unchanged."""
    Z = Z_stock + shrink * (Z_head - Z_stock) if shrink != 1.0 else Z_head.copy()
    if stock_buckets:
        back = np.array([f"{m['qtype']}|{bucket(m['n_opt'])}" in set(stock_buckets) for m in metas])
        Z[back] = Z_stock[back]
    return Z.astype(np.float32)


def choose_shrink(Z_head, Z_stock, G, M, metas) -> tuple[float, dict]:
    """The shrink factor with the lowest macro NLL on a held-out selection split (ties go to the smaller factor:
    when the head does not clearly help on unseen tasks, stay closer to the untouched model)."""
    scores = {}
    for s in SHRINKS:
        mac = macro(softmax(adjust(Z_head, Z_stock, metas, s), M), G, M, metas)
        scores[s] = mac["nll"] if mac else float("inf")
    best = min(SHRINKS, key=lambda s: (round(scores[s], 6), s))
    return best, {str(s): round(v, 5) for s, v in scores.items()}


def choose_stock_buckets(Z, Z_stock, G, M, metas, min_n: int = 100) -> tuple[list[str], dict]:
    """(qtype | option-count) buckets where the head's NLL on the held-out selection split is WORSE than the stock
    readout's: those answer with the stock readout. Buckets with fewer than `min_n` gold questions are left alone."""
    back, table = [], {}
    P, P0 = softmax(Z, M), softmax(Z_stock, M)
    for k, v in sorted(_groups(metas, lambda m: f"{m['qtype']}|{bucket(m['n_opt'])}").items()):
        a, b = summarize(P[v], G[v], M[v]), summarize(P0[v], G[v], M[v])
        if a.get("n", 0) < min_n:
            continue
        table[k] = {"n": a["n"], "nll_head": round(a["nll"], 5), "nll_stock": round(b["nll"], 5)}
        if a["nll"] > b["nll"]:
            back.append(k)
    return back, table


# ---------------------------------------------------------------- calibration

def _ece(z, gold, mask, a, b) -> float:
    return summarize(softmax(z / temperature(a, b, mask.sum(-1))[:, None], mask), gold, mask)["ece"]


def fit_temperatures(Z, G, M, metas, min_n: int = 200, slope_gain: float = 0.002, ece_slack: float = 0.002) -> dict:
    """Per question type, T(n) = exp(a + b ln n).

    The calibration questions are split in two halves by a hash of their request id. A temperature is fitted on
    half A and ACCEPTED only if on half B it lowers the NLL and does not raise the ECE (by more than `ece_slack`);
    otherwise the type keeps T = 1. The option-count slope b is kept only if it lowers half B's NLL by more than
    `slope_gain` on top of the single temperature (never for yes/no questions: they all have two options).
    The accepted form is then refitted on both halves.
    """
    qt = np.array([m["qtype"] for m in metas])
    half = np.array([text_hash("cal|" + str(m.get("rid", m["id"])).split("#")[0]) % 2 for m in metas])
    has = G.sum(-1) > 0
    out = {}
    for name in QTYPES:
        sel = (qt == name) & has
        A, B = sel & (half == 0), sel & (half == 1)
        rec = {"a": 0.0, "b": 0.0, "form": "identity", "n_fit": int(A.sum()), "n_check": int(B.sum())}
        out[name] = rec
        if min(A.sum(), B.sum()) < min_n:
            rec["note"] = f"fewer than {min_n} questions in a half: T = 1"
            continue
        zb, gb, mb = Z[B], G[B], M[B]
        rec["nll_check_before"], rec["ece_check_before"] = round(nll_at(zb, gb, mb), 5), round(_ece(zb, gb, mb, 0, 0), 5)
        a1, _ = fit_temperature(Z[A], G[A], M[A], slope=False)
        n1, e1 = nll_at(zb, gb, mb, a1, 0.0), _ece(zb, gb, mb, a1, 0.0)
        if not (n1 < rec["nll_check_before"] and e1 <= rec["ece_check_before"] + ece_slack):
            rec.update(nll_check_after=round(n1, 5), ece_check_after=round(e1, 5), note="single temperature rejected on the check half")
            continue
        form = "single"
        if name != "noul":
            a2, b2 = fit_temperature(Z[A], G[A], M[A], slope=True)
            n2, e2 = nll_at(zb, gb, mb, a2, b2), _ece(zb, gb, mb, a2, b2)
            if n2 < n1 - slope_gain and e2 <= rec["ece_check_before"] + ece_slack:
                form, n1, e1 = "slope", n2, e2
        a, b = fit_temperature(Z[sel], G[sel], M[sel], slope=form == "slope")
        rec.update(a=round(a, 5), b=round(b, 5), form=form, nll_check_after=round(n1, 5), ece_check_after=round(e1, 5))
    return out


def order_agreement(Z_a, M_a, metas_a, Z_b, M_b, metas_b) -> dict:
    """Two caches of the SAME questions with different option orders: how often is the chosen option the same?"""
    by_id = {(str(m.get("rid")), m["id"]): i for i, m in enumerate(metas_b)}
    same = n = 0
    for i, m in enumerate(metas_a):
        j = by_id.get((str(m.get("rid")), m["id"]))
        if j is None or m["qtype"] == "score" or m["n_opt"] < 2 or m["perm"] == metas_b[j]["perm"]:
            continue
        ka, kb = m["n_opt"], metas_b[j]["n_opt"]
        a = m["perm"][int(np.argmax(np.where(M_a[i, :ka], Z_a[i, :ka], -1e30)))]
        b = metas_b[j]["perm"][int(np.argmax(np.where(M_b[j, :kb], Z_b[j, :kb], -1e30)))]
        same += a == b; n += 1
    return {"n": n, "agreement": same / max(n, 1)}


# ---------------------------------------------------------------- evaluation sets, selection, the final report
# shared by train_cached.py and train_online.py, so both decide and report in exactly the same way

def cache_signature(c: Cache, taps: bool = True, opts: bool = False) -> tuple:
    """What two caches must share to be used together: backbone, layout, cue, option rule (and the taps the head reads).
    A cache written before option rules existed showed the options as they arrive: "raw"."""
    s = [c.info.get(k) for k in ("model", "revision", "layout", "cue")] + [c.info.get("opt_rule") or "raw"]
    if taps:
        s += [tuple(c.taps or ()), tuple(c.opt_taps or ()) if opts else None]
    return tuple(s)


def open_eval(dev, sel, gate, device, **cache_kw) -> list[dict]:
    """[{name, role, cache, Z0, G, M}]: the evaluation caches by role, with the stock readout computed once."""
    ev = []
    for role, paths in (("dev", dev), ("sel", sel), ("gate", gate)):
        for p in paths or []:
            try:
                c = Cache(p, **cache_kw)
            except ValueError as e:
                raise SystemExit(f"{p}: a requested tap is not in this cache ({e})")
            ev.append({"name": Path(p).name, "role": role, "cache": c})
    if len({e["name"] for e in ev}) != len(ev):
        raise SystemExit("evaluation caches need distinct directory names")
    for e in ev:
        e["Z0"], e["G"], e["M"] = predict(None, e["cache"], False, device)
    return ev


def head_logits(model, ev: list[dict], use_opts: bool, device, roles=("dev", "sel")) -> dict:
    model.eval()
    return {e["name"]: predict(model, e["cache"], use_opts, device)[0] for e in ev if e["role"] in roles}


def _quick(Z, e) -> dict:
    P = softmax(Z, e["M"]); r = {"all": summarize(P, e["G"], e["M"])}
    if r["all"].get("n"):
        r["all"]["cc_acc"] = chance_corrected(r["all"]["acc"], r["all"]["chance"])
    mac = macro(P, e["G"], e["M"], e["cache"].meta)
    if mac:
        r["macro"] = mac
    return r


def selection_score(ev: list[dict], Zs: dict) -> tuple[float, float]:
    """`composite` on dev + sel for the logits {cache name: Z}. The gate splits are never looked at here."""
    return composite([_quick(Zs[e["name"]], e) for e in ev if e["role"] == "dev"],
                     [_quick(Zs[e["name"]], e) for e in ev if e["role"] == "sel"])


def finalize(model, ev: list[dict], cal: Cache | None = None, rev: dict | None = None, use_opts: bool = False,
             device="cpu", seed: int = 0) -> dict:
    """Everything that is decided AFTER training, and the report (`model=None`: the stock readout alone).

    shrink factor and per-bucket fallback to the stock readout: chosen on the `sel` caches;
    temperatures: fitted on `cal` for the adjusted logits; `gate` caches: reported only.
    `rev` = {"<cache name>-rev": Cache} of the same questions in mirrored option order (order agreement).
    Returns {shrink, stock_buckets, temperature, splits, composite, ...}; splits[name] holds `stock`,
    `head_raw` (the head as trained) and `final` (shrunk + fallback buckets + temperatures: what a release answers).
    """
    res = {}
    Zh = head_logits(model, ev, use_opts, device, roles=("dev", "sel", "gate")) if model is not None else {e["name"]: e["Z0"] for e in ev}
    shrink, back = 1.0, []
    sel = [e for e in ev if e["role"] == "sel"]
    if model is not None and sel:
        cat = lambda key: np.concatenate([e[key] for e in sel])
        metas = [m for e in sel for m in e["cache"].meta]
        Z_sel = np.concatenate([Zh[e["name"]] for e in sel])
        shrink, res["shrink_macro_nll_on_sel"] = choose_shrink(Z_sel, cat("Z0"), cat("G"), cat("M"), metas)
        back, res["bucket_nll_on_sel"] = choose_stock_buckets(adjust(Z_sel, cat("Z0"), metas, shrink), cat("Z0"), cat("G"), cat("M"), metas)
    elif model is not None:
        res["note"] = "no held-out selection cache: shrink = 1 and no fallback buckets were chosen (not a release configuration)"
    res["shrink"], res["stock_buckets"] = shrink, back
    shipped = lambda Z, Z0, metas: adjust(Z, Z0, metas, shrink, back) if model is not None else Z0

    temps = None
    if cal is not None:
        Zc0, Gc, Mc = predict(None, cal, False, device)
        Zc = shipped(predict(model, cal, use_opts, device)[0], Zc0, cal.meta) if model is not None else Zc0
        temps = fit_temperatures(Zc, Gc, Mc, cal.meta)
    res["temperature"] = temps or {}

    res["splits"], tables = {}, {}
    for e in ev:
        metas = e["cache"].meta
        Zf = shipped(Zh[e["name"]], e["Z0"], metas)
        r = {"role": e["role"], "stock": report(e["Z0"], e["G"], e["M"], metas)}
        if model is not None:
            r["head_raw"] = report(Zh[e["name"]], e["G"], e["M"], metas)
        r["final"] = report(Zf, e["G"], e["M"], metas, temps)
        r["categories"] = {"stock": category_table(softmax(e["Z0"], e["M"]), e["G"], e["M"], metas),
                           "final": category_table(probabilities(Zf, e["M"], metas, temps), e["G"], e["M"], metas)}
        res["splits"][e["name"]] = r
        tables[e["name"]] = {"stock": per_category(softmax(e["Z0"], e["M"]), e["G"], e["M"], metas),
                             "final": per_category(probabilities(Zf, e["M"], metas, temps), e["G"], e["M"], metas)}
        c = (rev or {}).get(e["name"] + "-rev")
        if c is not None:
            Zr0, _, Mr = predict(None, c, False, device)
            Zr = shipped(predict(model, c, use_opts, device)[0], Zr0, c.meta) if model is not None else Zr0
            r["order_agreement"] = {"stock": order_agreement(e["Z0"], e["M"], metas, Zr0, Mr, c.meta),
                                    "final": order_agreement(Zf, e["M"], metas, Zr, Mr, c.meta)}
    by_role = lambda role, kind: [res["splits"][e["name"]][kind] for e in ev
                                  if e["role"] == role and kind in res["splits"][e["name"]]]
    merged = lambda role, kind: {f"{e['name']}/{k}": v for e in ev if e["role"] == role for k, v in tables[e["name"]][kind].items()}
    res["composite"] = {}
    for held in ("sel", "gate"):
        if not by_role(held, "stock"):
            continue
        c = {kind: composite(by_role("dev", kind), by_role(held, kind))[0] for kind in ("stock", "head_raw", "final")
             if by_role("dev", kind)}
        c["final_minus_stock"] = bootstrap_gain(merged("dev", "final"), merged("dev", "stock"), merged(held, "final"),
                                                merged(held, "stock"), seed=seed)
        res["composite"][f"dev+{held}"] = c
    return res


def print_summary(res: dict, tag: str = "") -> None:
    for name, r in res["splits"].items():
        for kind in ("stock", "head_raw", "final"):
            a = r.get(kind, {}).get("all", {})
            if a.get("n"):
                mac = r[kind].get("macro") or {}
                print(f"{tag}{name:14s} {r['role']:4s} {kind:8s} n {a['n']:>7,} acc {a['acc']:.4f} (chance {a['chance']:.3f}) "
                      f"nll {a['nll']:.4f} ece {a['ece']:.4f} | macro cc-acc {100 * mac.get('cc_acc', float('nan')):.2f} "
                      f"over {mac.get('categories', 0)} tasks")
        if "order_agreement" in r:
            oa = r["order_agreement"]
            print(f"{tag}{name:14s} order agreement: stock {oa['stock']['agreement']:.4f}, final {oa['final']['agreement']:.4f} "
                  f"(n {oa['final']['n']:,})")
    for k, c in res["composite"].items():
        g = c["final_minus_stock"]
        line = " | ".join(f"{kind} {100 * c[kind]:.2f}" for kind in ("stock", "head_raw", "final") if kind in c)
        if "gain" in g:
            line += f" | final - stock {100 * g['gain']:+.2f} (95% {100 * g['ci95'][0]:+.2f} .. {100 * g['ci95'][1]:+.2f} over tasks)"
        print(f"{tag}composite {k}: {line}")
    temps = res.get("temperature") or {}
    print(f"{tag}shrink {res['shrink']} | stock buckets {res['stock_buckets'] or 'none'} | temperatures "
          + (", ".join(f"{q}: {t['form']} a={t['a']} b={t['b']}" for q, t in temps.items()) or "not fitted"))
