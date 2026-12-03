"""Accuracy, NLL, Brier, ECE and temperature fitting for option probabilities (numpy only)."""
from __future__ import annotations
import numpy as np

T_MIN, T_MAX = 0.05, 20.0


def softmax(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = np.where(mask, z, -1e30)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z) * mask
    return e / e.sum(-1, keepdims=True)


def temperature(a: float, b: float, n) -> np.ndarray:
    """T(n) = exp(a + b ln n) = e^a * n^b for a question with n options, clipped to [0.05, 20].
    b = 0 is one temperature for every option count; b may be negative (sharper with more options) or positive."""
    return np.clip(np.exp(a + b * np.log(np.asarray(n, dtype=np.float64))), T_MIN, T_MAX)


def nll_at(z: np.ndarray, gold: np.ndarray, mask: np.ndarray, a: float = 0.0, b: float = 0.0) -> float:
    """Mean negative log-likelihood of the gold distribution under softmax(z / T(n)). Rows must have gold."""
    p = softmax(z / temperature(a, b, mask.sum(-1))[:, None], mask)
    return float(-(gold * np.log(np.clip(p, 1e-12, 1))).sum(-1).mean())


def summarize(p: np.ndarray, gold: np.ndarray, mask: np.ndarray, n_bins: int = 15) -> dict:
    """p [N,K] probabilities, gold [N,K] target distribution (rows may be all-zero = no gold), mask [N,K]."""
    has = gold.sum(-1) > 0
    if not has.any():
        return {"n": 0}
    p, gold, mask = p[has], gold[has], mask[has]
    top = p.argmax(-1)
    correct = gold[np.arange(len(p)), top] > 0
    conf = p.max(-1)
    nll = -(gold * np.log(np.clip(p, 1e-12, 1))).sum(-1)
    brier = (((p - (gold > 0) / np.maximum((gold > 0).sum(-1, keepdims=True), 1)) ** 2) * mask).sum(-1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = sum(abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(n_bins) if (bins == b).any())
    # chance = picking uniformly among the shown options (several gold options count as several ways to be right)
    chance = ((gold > 0).sum(-1) / mask.sum(-1)).mean()
    return {"n": int(len(p)), "acc": float(correct.mean()), "chance": float(chance), "nll": float(nll.mean()),
            "brier": float(brier.mean()), "ece": float(ece), "conf": float(conf.mean())}


def chance_corrected(acc: float, chance: float) -> float:
    """0 = guessing, 1 = always right. The Decision Index scores accuracy this way, so selection does too."""
    return (acc - chance) / max(1e-9, 1.0 - chance)


def fit_temperature(z: np.ndarray, gold: np.ndarray, mask: np.ndarray, slope: bool = True) -> tuple[float, float]:
    """(a, b) of T(n) = exp(a + b ln n) minimising the NLL: grid, then a finer grid around the best point.
    `slope=False` fits a single temperature (b = 0)."""
    has = gold.sum(-1) > 0
    z, gold, mask = z[has], gold[has], mask[has]
    if not len(z):
        return 0.0, 0.0
    bs = (-1.0, -0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6, 1.0) if slope else (0.0,)
    best = (nll_at(z, gold, mask), 0.0, 0.0)
    for a in np.linspace(np.log(0.2), np.log(16.0), 25):
        for b in bs:
            v = nll_at(z, gold, mask, a, b)
            if v < best[0]:
                best = (v, float(a), float(b))
    _, a0, b0 = best
    for a in np.linspace(a0 - 0.2, a0 + 0.2, 17):
        for b in (np.linspace(b0 - 0.15, b0 + 0.15, 9) if slope else (0.0,)):
            v = nll_at(z, gold, mask, a, b)
            if v < best[0]:
                best = (v, float(a), float(b))
    return best[1], best[2]
