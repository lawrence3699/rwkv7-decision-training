"""A fused CUDA kernel for the RWKV-7 WKV recurrence, registered in the model code's own `RWKV7_WKV_FUNCTIONS`.

Why: the official Transformers-format model computes the recurrence with a few dozen PyTorch operations per chunk
(`rwkv7_chunked`, fp32). On the real 2.9B model that was 64% of a training step (scripts/j5/ft/diag_speed.py,
2026-11-27). RWKV's own training code uses one CUDA kernel with a hand-written backward pass instead; this is that
kernel with what the forked reading needs on top: an initial state, the final state, and gradients through both
(src/j5ft/cuda/wkv7s.cu). fp32 throughout, like the function it replaces.

Compiled on first use with torch.utils.cpp_extension (needs nvcc of the CUDA version torch was built with, and ninja).
scripts/j5/ft/test_wkv_cuda.py checks values and every gradient against the official function in fp64.
"""
from __future__ import annotations
import sys
from pathlib import Path

import torch

HEAD = 64
CHUNK = 8          # the backward pass reloads a stored state every CHUNK tokens (see wkv7s.cu)
_loaded = False


def _load():
    global _loaded
    if _loaded:
        return
    from torch.utils.cpp_extension import load
    d = Path(__file__).resolve().parent / "cuda"
    load(name="j5wkv7s", sources=[str(d / "wkv7s.cu"), str(d / "wkv7s_op.cpp")], is_python_module=False, verbose=False,
         extra_cuda_cflags=["-res-usage", f"-D_C_={HEAD}", "-O3", "-Xptxas", "-O3", "--extra-device-vectorization"])
    _loaded = True


class _Wkv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, q, k, v, a, b, s0):
        B, T, H, C = w.shape
        need = any(ctx.needs_input_grad)
        ch = CHUNK if need else T                       # without gradients only the final state is stored
        nc = (T + ch - 1) // ch
        y = torch.empty_like(w); sa = torch.empty_like(w)
        s = torch.empty(B, H, nc, C, C, device=w.device, dtype=torch.float32)
        torch.ops.j5wkv7s.forward(ch, w, q, k, v, a, b, s0, y, s, sa)
        if need:        # through save_for_backward, not attributes of ctx: torch.utils.checkpoint works by hooking saved
            ctx.save_for_backward(w, q, k, v, a, b, s, sa); ctx.ch = ch      # tensors, an attribute would keep all of them alive
        return y, s[:, :, nc - 1].transpose(-1, -2).contiguous()

    @staticmethod
    def backward(ctx, dy, dsT):
        w, q, k, v, a, b, s, sa = ctx.saved_tensors; ch = ctx.ch
        B, T, H, C = w.shape
        dy = torch.zeros_like(w) if dy is None else dy.contiguous()
        dsT = torch.zeros(B, H, C, C, device=w.device, dtype=torch.float32) if dsT is None else dsT.contiguous()
        dw, dq, dk, dv, da, db = (torch.empty_like(w) for _ in range(6))
        ds0 = torch.empty(B, H, C, C, device=w.device, dtype=torch.float32)
        torch.ops.j5wkv7s.backward(ch, w, q, k, v, a, b, dy, s, sa, dsT, dw, dq, dk, dv, da, db, ds0)
        return dw, dq, dk, dv, da, db, ds0


def wkv_cuda(r, w_log, k, v, kk, a, state, cu_seq_lens=None, **kwargs):
    """Drop-in for the registry's `chunked` entry: [B, T, H, 64] inputs, [B, H, 64, 64] state (value, key)."""
    if cu_seq_lens is not None:
        raise ValueError("the CUDA WKV does not read packed batches")
    if r.shape[-1] != HEAD or not r.is_cuda:
        raise ValueError(f"the CUDA WKV is compiled for head size {HEAD} on a GPU")
    _load()
    with torch.autocast(device_type="cuda", enabled=False):
        f = lambda t: t.float().contiguous()            # noqa: E731
        kk32, a32 = f(kk), f(a)
        y, new = _Wkv.apply(f(w_log), f(r), f(k), f(v), -kk32, kk32 * a32, f(state))
    return y.to(r.dtype), new.to(state.dtype)


wkv_cuda._j5ft_fp32 = True       # j5ft.model.install_fp32_wkv leaves it alone


def install_cuda_wkv(model) -> None:
    """Put the kernel in the model code's registry under `chunked` (the blocks pick their fast linear path by that
    name). Compiles it now, so a missing toolchain fails here and not in the first training step."""
    _load()
    sys.modules[type(model).__module__].RWKV7_WKV_FUNCTIONS["chunked"] = wkv_cuda
