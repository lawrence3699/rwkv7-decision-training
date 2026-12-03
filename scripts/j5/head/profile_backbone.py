"""Where does the frozen backbone spend its time? (GPU only; a few minutes.)

    PYTHONPATH=src python scripts/j5/head/profile_backbone.py --revision <commit> [--tokens 65536]

For a few (sequences x length) shapes of the same token budget: tokens/s and peak memory of one prefill pass, the
share of time inside the WKV function (the official code's chunk-parallel recurrence) and, per --chunks, the same
with other chunk sizes. With --tf32 the fp32 state math may use TF32 matmuls; the last-position logits are then
compared with the default (max |dp| over the batch) so a faster setting is never taken blind.
"""
import argparse, functools, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from j5head.loading import DEFAULT_MODEL, load_backbone   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--revision", required=True)
    ap.add_argument("--tokens", type=int, default=65536); ap.add_argument("--shapes", default="512,1024,2048,4096")
    ap.add_argument("--chunks", default="64"); ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    net, _ = load_backbone(a.model, a.revision, "cuda")
    core = getattr(net, "rwkv7", net)
    mod = sys.modules[type(core).__module__]
    reg, chunked = mod.RWKV7_WKV_FUNCTIONS, mod.rwkv7_chunked
    print("config:", {k: getattr(core.config, k, None) for k in ("wkv_implementation", "wkv_state_dtype", "hidden_size",
                                                                 "num_hidden_layers", "head_dim", "num_heads")}, flush=True)
    spent = {"wkv": 0.0}

    def timed(fn):
        @functools.wraps(fn)
        def run(*args, **kw):
            torch.cuda.synchronize(); t = time.perf_counter()
            out = fn(*args, **kw)
            torch.cuda.synchronize(); spent["wkv"] += time.perf_counter() - t
            return out
        return run

    def variant(chunk):
        def fn(r, w_log, k, v, kk, a_, state, cu_seq_lens=None, **kw):
            assert cu_seq_lens is None
            return chunked(r, w_log, k, v, kk, a_, state, chunk_size=chunk)
        return fn

    original = reg["chunked"]
    g = torch.Generator().manual_seed(0)

    @torch.no_grad()
    def bench(ids, label):
        best, logits = None, None
        for _ in range(a.reps + 1):                               # the first pass warms up and is dropped
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); spent["wkv"] = 0.0
            torch.cuda.synchronize(); t = time.perf_counter()
            out = core(input_ids=ids, use_cache=True)
            torch.cuda.synchronize(); dt = time.perf_counter() - t
            logits = net.get_output_embeddings()(out.last_hidden_state[:, -1]).float().softmax(-1).cpu() \
                if hasattr(net, "get_output_embeddings") and net.get_output_embeddings() is not None else None
            del out
            if best is None or dt < best[0]:
                best = (dt, spent["wkv"], torch.cuda.max_memory_allocated() / 2 ** 30)
        dt, wkv, peak = best
        print(f"{label:34s} {ids.numel() / dt:>8,.0f} tok/s | {dt:6.2f} s | wkv {100 * wkv / dt:4.1f}% | peak {peak:5.1f} GB", flush=True)
        return logits

    for T in [int(x) for x in a.shapes.split(",")]:
        B = max(1, a.tokens // T)
        ids = torch.randint(1, 65000, (B, T), generator=g).cuda()
        ref = None
        for chunk in [int(x) for x in a.chunks.split(",")]:
            reg["chunked"] = timed(original if chunk == 64 else variant(chunk))
            try:
                p = bench(ids, f"B={B:<4d} T={T:<5d} chunk={chunk:<4d}")
            except (ValueError, torch.cuda.OutOfMemoryError) as e:
                print(f"B={B} T={T} chunk={chunk}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                torch.cuda.empty_cache(); continue
            if chunk == 64:
                ref = p
            elif ref is not None and p is not None:
                print(f"{'':34s} vs chunk 64: max |dp| {float((p - ref).abs().max()):.5f}, same top-1 {float((p.argmax(-1) == ref.argmax(-1)).float().mean()):.3f}")
        if a.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
            reg["chunked"] = timed(original)
            p = bench(ids, f"B={B:<4d} T={T:<5d} chunk=64 +tf32")
            if ref is not None and p is not None:
                print(f"{'':34s} vs default: max |dp| {float((p - ref).abs().max()):.5f}, same top-1 {float((p.argmax(-1) == ref.argmax(-1)).float().mean()):.3f}")
            torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    reg["chunked"] = original


if __name__ == "__main__":
    main()
