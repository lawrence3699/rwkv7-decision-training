"""Temperature calibration.

Deployment calibration (plan 4.3): one temperature per (domain family x question type x
option-count bucket), fitted by minimising NLL (soft cross-entropy when a row carries soft
labels) on dev/cal predictions, shrunk towards one global temperature in log space with
weight n / (n + k), and clamped to [0.3, 5]. Buckets with no fitted group fall back to the
global temperature.

The Laya refit protocol for the 49-suite benchmark is ``laya_refit``: it calls
``mac_laya.benchmark_repair.calibration_repair`` unchanged (source-order half fit / half held,
grid 0.2..10 x160, one temperature per Laya bucket, 15-bin ECE).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .predictions import valid_indices

T_MIN, T_MAX = 0.3, 5.0
SHRINKAGE_K = 100.0
VERSION = "macjev-temperatures-v1"

FAMILY_BY_CATEGORY_PREFIX = (("typed_official", "typed"), ("typed_synthetic", "typed_synth"), ("general_", "general"),
                             ("intent", "intent"), ("nli", "nli"), ("theme_", "theme"), ("mac_", "mac"),
                             ("long_", "long"))


def family(category: str) -> str:
    for prefix, fam in FAMILY_BY_CATEGORY_PREFIX:
        if category.startswith(prefix):
            return fam
    return "other"


def option_bucket(k: int) -> str:
    return "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11-20" if k <= 20 else "21+"


def group_key(row: dict) -> str:
    return f"{family(row['category'])}|{row['qtype']}|{option_bucket(len(row['names']))}"


def _targets(row: dict):
    """("soft", q) for soft-labelled rows (soft cross-entropy), else ("valid", indices) (-log P(valid set))."""
    if row.get("soft"):
        q = np.asarray(row["soft"], float)
        return "soft", q / q.sum()
    return "valid", np.asarray(valid_indices(row), int)


def _nll_at(logits: list[np.ndarray], targets: list, t: float) -> float:
    tot = 0.0
    for z, (kind, q) in zip(logits, targets):
        zz = z / t
        zz = zz - zz.max()
        logp = zz - math.log(np.exp(zz).sum())
        if kind == "soft":
            tot -= float((q * logp).sum())
        else:
            m = logp[q]
            tot -= float(np.log(np.exp(m - m.max()).sum()) + m.max())
    return tot / max(1, len(logits))


def fit_temperature(rows: list[dict], lo: float = T_MIN, hi: float = T_MAX) -> float:
    """Minimise mean NLL over log T in [lo, hi] (bounded Brent)."""
    from scipy.optimize import minimize_scalar
    rows = [r for r in rows if r.get("status") == "ok"]
    if not rows:
        return 1.0
    zs = [np.asarray(r["logits"], float) for r in rows]
    qs = [_targets(r) for r in rows]
    res = minimize_scalar(lambda lt: _nll_at(zs, qs, math.exp(lt)), bounds=(math.log(lo), math.log(hi)),
                          method="bounded", options={"xatol": 1e-4})
    return float(min(hi, max(lo, math.exp(res.x))))


def fit_temperatures(rows: list[dict], shrinkage_k: float = SHRINKAGE_K, lo: float = T_MIN, hi: float = T_MAX,
                     min_group: int = 1, fitted_on: list[str] | None = None) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        raise ValueError("no ok prediction rows to calibrate on")
    t_global = fit_temperature(ok, lo, hi)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in ok:
        groups[group_key(r)].append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        if len(rs) < min_group:
            continue
        t_raw = fit_temperature(rs, lo, hi)
        w = len(rs) / (len(rs) + shrinkage_k)
        t = math.exp(w * math.log(t_raw) + (1 - w) * math.log(t_global))
        out[key] = {"T": float(min(hi, max(lo, t))), "T_raw": t_raw, "n": len(rs), "weight": w}
    return {"version": VERSION, "global": t_global, "groups": out, "clamp": [lo, hi], "shrinkage_k": shrinkage_k,
            "key": "family|qtype|option_bucket", "n_rows": len(ok), "fitted_on": fitted_on or []}


def lookup(temps: dict, row: dict) -> float:
    g = temps.get("groups", {}).get(group_key(row))
    t = g["T"] if g else temps.get("global", 1.0)
    lo, hi = temps.get("clamp", [T_MIN, T_MAX])
    return float(min(hi, max(lo, t)))


# ------------------------------------------------------------------------------ Laya 49-suite refit
def laya_refit(pred_rows: list[dict], shipped_cfg: dict | None = None) -> dict:
    """Laya's published calibration-repair protocol on t4 prediction rows (source order kept).

    ``shipped_cfg`` = {"temperature": [c, s, n], "temperature_by_options": {...}} of the model; our
    models ship none, so the default is all 1.0 (only matters for buckets with < 25 fit rows).
    """
    from mac_laya.benchmark_repair import calibration_repair
    from .suites import published_t4

    expected = published_t4()["calibration_repair"]["laya"]["per_suite"]
    conv = []
    for r in pred_rows:
        m = r.get("meta") or {}
        suite = m.get("t4_suite")
        if suite is None or not str(m.get("suite", "")).startswith("t4."):
            continue
        if r.get("status") != "ok":
            raise ValueError(f"{r['id']}: the Laya refit protocol has no rule for unsupported rows")
        conv.append({"source": "advertised:" + suite, "group_id": r["group_id"], "qtype": r["qtype"],
                     "logits": r["logits"], "valid_indices": valid_indices(r)})
    cfg = shipped_cfg or {"temperature": [1.0, 1.0, 1.0], "temperature_by_options": {}}
    return calibration_repair(conv, cfg, expected)
