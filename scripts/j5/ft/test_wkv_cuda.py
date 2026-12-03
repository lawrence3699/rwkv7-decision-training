"""The CUDA WKV kernel (src/j5ft/wkv_cuda.py) against the official functions of the model code, on a GPU.

    python scripts/j5/ft/test_wkv_cuda.py [--ref-dir <dir with rwkv7_ref/modeling_rwkv7.py>]      # default: the cached 2.9B code

Truth = the official `rwkv7_chunked` computed in fp64. Compared with it, for several shapes (padding rows, a
non-zero initial state, lengths that are not a multiple of the chunk): the outputs, the final state, and the
gradients with respect to r, w_log, k, v, kk, a and the initial state, under random upstream gradients on the
outputs and on the final state. The fp32 official function is measured the same way: the kernel has to be about
as close to the truth as that one is. Then speed: forward + backward of both on three shapes.
"""
from __future__ import annotations
import argparse, importlib, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import torch


def official(ref_dir: str | None):
    if ref_dir:
        sys.path.insert(0, ref_dir)
        return importlib.import_module("rwkv7_ref.modeling_rwkv7")
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from j5ft.model import MODEL_29B, REV_29B
    cls = get_class_from_dynamic_module("modeling_rwkv7.Rwkv7ForCausalLM", MODEL_29B, revision=REV_29B)
    return sys.modules[cls.__module__]


def make(B, T, H, seed, pad=True, state=True, dev="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)                    # noqa: E731
    x = {"r": rn(B, T, H, 64) * 0.5, "w": rn(B, T, H, 64) * 2, "k": rn(B, T, H, 64) * 0.5, "v": rn(B, T, H, 64) * 0.5,
         "kk": rn(B, T, H, 64), "a": rn(B, T, H, 64), "s0": (rn(B, H, 64, 64) * 0.1 if state else torch.zeros(B, H, 64, 64, dtype=torch.float64))}
    keep = torch.ones(B, T, 1, 1, dtype=torch.float64)
    if pad and B > 1 and T > 3:
        for b in range(1, B):
            keep[b, max(1, T - 1 - 3 * b):] = 0
    gy, gs = rn(B, T, H, 64), rn(B, H, 64, 64) * 0.3
    return {k_: v_.to(dev) for k_, v_ in x.items()}, keep.to(dev), gy.to(dev), gs.to(dev)


def run(fn, x, keep, gy, gs, dtype):
    """The loss and its gradients with respect to the raw inputs, through the same pre-processing as the model's."""
    leaves = {k_: v_.to(dtype).clone().requires_grad_(True) for k_, v_ in x.items()}
    keep = keep.to(dtype)
    w_log = -0.6065306597126334 * torch.sigmoid(leaves["w"]) * keep
    k = leaves["k"] * keep; v = leaves["v"] * keep
    kk = torch.nn.functional.normalize(leaves["kk"], dim=-1) * keep
    a = torch.sigmoid(leaves["a"])
    y, sT = fn(leaves["r"], w_log, k, v, kk, a, leaves["s0"])
    loss = (y.double() * gy).sum() + (sT.double() * gs).sum()
    grads = torch.autograd.grad(loss, list(leaves.values()))
    return y.detach().double(), sT.detach().double(), {k_: g.double() for k_, g in zip(leaves, grads)}


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ref-dir", default=None); ap.add_argument("--tol", type=float, default=2e-4)
    args = ap.parse_args()
    mod = official(args.ref_dir)
    from j5ft.wkv_cuda import wkv_cuda
    truth = lambda r, w, k, v, kk, a, s: mod.rwkv7_chunked(r, w, k, v, kk, a, s, compute_dtype=torch.float64)      # noqa: E731
    chunked32 = lambda r, w, k, v, kk, a, s: mod.rwkv7_chunked(r, w, k, v, kk, a, s)                             # noqa: E731
    worst = 0.0
    for i, (B, T, H, pad, state) in enumerate([(3, 37, 4, True, True), (2, 200, 5, True, True), (1, 1, 3, False, True), (5, 16, 2, True, False),
                                               (4, 8, 2, False, True), (2, 9, 2, True, True), (1, 700, 2, False, True)]):
        x, keep, gy, gs = make(B, T, H, 100 + i, pad, state)
        y0, s0, g0 = run(truth, x, keep, gy, gs, torch.float64)
        row = {}
        for name, fn in (("cuda", wkv_cuda), ("chunked-fp32", chunked32)):
            y1, s1, g1 = run(fn, x, keep, gy, gs, torch.float32)
            e = {"y": rel(y1, y0), "state": rel(s1, s0), **{k_: rel(g1[k_], g0[k_]) for k_ in g0}}
            row[name] = e
        c = row["cuda"]; worst = max(worst, max(c.values()))
        print(f"B{B} T{T} H{H} pad={pad} state={state}")
        for name, e in row.items():
            print(f"   {name:13s} " + " ".join(f"{k_}={v_:.1e}" for k_, v_ in e.items()))
    # the recurrence on its own definition, token by token (fp64): the truth above is the chunked rearrangement
    x, keep, gy, gs = make(2, 40, 3, 7, True, True)
    seq = lambda r, w, k, v, kk, a, s: mod.rwkv7_recurrent(r, w, k, v, kk, a, s, compute_dtype=torch.float64)       # noqa: E731
    ya, sa_, ga = run(seq, x, keep, gy, gs, torch.float64); yb, sb, gb = run(wkv_cuda, x, keep, gy, gs, torch.float32)
    e = {"y": rel(yb, ya), "state": rel(sb, sa_), **{k_: rel(gb[k_], ga[k_]) for k_ in ga}}
    worst = max(worst, max(e.values()))
    print("against the token-by-token reference: " + " ".join(f"{k_}={v_:.1e}" for k_, v_ in e.items()))
    # no gradients: values only
    with torch.no_grad():
        f32 = {k_: v_.float() for k_, v_ in x.items()}
        w_log = -0.6065306597126334 * torch.sigmoid(f32["w"]); kk = torch.nn.functional.normalize(f32["kk"], dim=-1); a = torch.sigmoid(f32["a"])
        y1, s1 = wkv_cuda(f32["r"], w_log, f32["k"], f32["v"], kk, a, f32["s0"])
        y2, s2 = mod.rwkv7_chunked(f32["r"], w_log, f32["k"], f32["v"], kk, a, f32["s0"])
        print(f"no-grad path: y {rel(y1.double(), y2.double()):.1e} state {rel(s1.double(), s2.double()):.1e}")
        worst = max(worst, rel(y1.double(), y2.double()), rel(s1.double(), s2.double()))
    # speed
    sync = torch.cuda.synchronize
    for B, T, H in ((36, 256, 40), (200, 48, 40), (1, 8192, 40)):
        x, keep, gy, gs = make(B, T, H, 5, False, True)
        out = {}
        for name, fn in (("cuda", wkv_cuda), ("chunked-fp32", chunked32)):
            ts = []
            for _ in range(3):
                sync(); t0 = time.time(); run(fn, x, keep, gy, gs, torch.float32); sync(); ts.append(time.time() - t0)
            out[name] = min(ts)
        print(f"speed B{B} T{T} H{H}: cuda {1e3 * out['cuda']:.1f} ms | chunked {1e3 * out['chunked-fp32']:.1f} ms | x{out['chunked-fp32'] / out['cuda']:.1f}")
    print(f"worst relative difference of the kernel against fp64: {worst:.1e} (tolerance {args.tol:.0e})")
    print("WKV CUDA TEST", "PASS" if worst <= args.tol else "FAIL")
    sys.exit(0 if worst <= args.tol else 1)


if __name__ == "__main__":
    main()
