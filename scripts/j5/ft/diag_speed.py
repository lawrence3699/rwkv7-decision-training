"""Where does the time of a training micro-batch go? (step 1 of the 2.9B plan measured 1,166 tokens/s; the plan
assumed 4,000+). Real model, GPU; nothing is trained.

    python scripts/j5/ft/diag_speed.py --out runs/ft29-s1/diag_speed.json [--batches 8] [--variants base,nospread,...]

  batches    the first micro-batches of the 1/10 corpus in training order: per batch the number of trunk calls
             (preamble pass + answer groups), their padded tokens, forward / loss / backward seconds
  variants   the same batches under another setting (see VARIANTS)
  profile    torch.profiler over one batch: the operators the time goes to
  kernel     the WKV function alone, forward + backward, on three shapes
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import torch

import j5ft.model as fm
from j5head.layout import cue_code_ids
from j5head.loading import frozen_codes, load_backbone, resolve_revision
from j5ft.data import Plan, line_offsets, rows_of, windows
from j5ft.loss import ft_loss
from j5ft.model import MODEL_29B, REV_29B, TrainableRwkv, prepare_trainable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_29B); ap.add_argument("--revision", default=REV_29B)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "pool-j5" / "head-corpus-v3")); ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=8); ap.add_argument("--micro", type=int, default=8192)
    ap.add_argument("--variants", default="base,nospread,seqs64,nocp")
    ap.add_argument("--no-profile", action="store_true"); ap.add_argument("--no-kernel", action="store_true")
    ap.add_argument("--wkv", default="chunked", choices=["chunked", "cuda"], help="the WKV everything here runs with (variant base = this one)")
    args = ap.parse_args()
    dev = "cuda"
    sync = torch.cuda.synchronize
    res = {"flags": {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                     "float32_matmul_precision": torch.get_float32_matmul_precision()}}
    print("flags", res["flags"], flush=True)

    def save():
        json.dump(res, open(args.out, "w"), indent=1)

    revision = resolve_revision(args.model, args.revision)
    model, enc = load_backbone(args.model, revision, dev, None)
    codes, _ = frozen_codes(enc); ids = cue_code_ids(enc, codes, "paren")
    prepare_trainable(model, args.wkv); res["wkv"] = args.wkv
    req_file = str(Path(args.corpus) / "mini.jsonl"); offsets = line_offsets(req_file)
    plan = Plan(requests=req_file, max_tokens=34304, window=600, limit_requests=600, micro_tokens=args.micro, ans_tokens=args.micro)
    bs = next(iter(windows(plan, offsets, enc, codes)))[3][: args.batches + 1]
    print(f"{len(bs)} batches (the first is the warm-up)", flush=True)

    calls = []

    def timed_trunk(tm):
        inner = tm.trunk

        def trunk(ids_, mask, state=None):
            sync(); t0 = time.time()
            out = inner(ids_, mask, state)
            sync(); calls.append((tuple(ids_.shape), time.time() - t0, state is not None))
            return out
        tm.trunk = trunk

    def run(tag: str, tm, ans_tokens: int, max_seqs: int):
        timed_trunk(tm)
        rows = []
        for bi, bt in enumerate(bs):
            calls.clear(); model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(); sync(); t0 = time.time()
            c, z, owner, qidx = tm.forward_batch([it[1] for it in bt], ans_tokens, max_seqs, True)
            sync(); t1 = time.time()
            metas, pairs = rows_of(bt, owner, qidx)
            loss, wsum, _ = ft_loss(c, z, metas, pairs)
            sync(); t2 = time.time()
            (loss * wsum).backward()
            sync(); t3 = time.time()
            pre = [x for x in calls if not x[2]]; ans = [x for x in calls if x[2]]
            rows.append({"requests": len(bt), "answers": len(owner), "tokens": sum(it[1].n_tokens_forked for it in bt),
                         "preamble_shape": list(pre[0][0]), "preamble_fwd_s": round(pre[0][1], 3),
                         "answer_groups": len(ans), "answer_padded_tokens": sum(s[0] * s[1] for s, _, _ in ans),
                         "answer_fwd_s": round(sum(x[1] for x in ans), 3), "forward_s": round(t1 - t0, 3), "loss_s": round(t2 - t1, 3),
                         "backward_s": round(t3 - t2, 3), "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)})
            if bi:
                print(tag, json.dumps(rows[-1]), flush=True)
        rows = rows[1:]
        tok = sum(r["tokens"] for r in rows); secs = sum(r["forward_s"] + r["loss_s"] + r["backward_s"] for r in rows)
        s = {"tokens_per_second": round(tok / secs), "mean_tokens": round(tok / len(rows)), "mean_answer_groups": sum(r["answer_groups"] for r in rows) / len(rows),
             "forward_share": round(sum(r["forward_s"] for r in rows) / secs, 3), "backward_share": round(sum(r["backward_s"] for r in rows) / secs, 3),
             "peak_gb": max(r["peak_gb"] for r in rows)}
        res[tag] = {"summary": s, "batches": rows}
        print(tag, "SUMMARY", json.dumps(s), flush=True); save()

    for v in [x for x in args.variants.split(",") if x]:
        try:
            fm.ANSWER_SPREAD = 1.5
            if v == "base":
                run(v, TrainableRwkv(model, ids, checkpointing=True), args.micro, 256)
            elif v == "nospread":            # answer blocks of a batch in as few groups as the token budget allows
                fm.ANSWER_SPREAD = None
                run(v, TrainableRwkv(model, ids, checkpointing=True), args.micro, 256)
            elif v == "seqs64":              # fewer forked states alive at once
                run(v, TrainableRwkv(model, ids, checkpointing=True), args.micro, 64)
            elif v == "nocp":                # no checkpointing, answer groups as in base
                run(v, TrainableRwkv(model, ids, checkpointing=False), args.micro, 256)
            elif v == "cuda":                # the fused CUDA kernel of j5ft.wkv_cuda in place of the official function
                from j5ft.wkv_cuda import install_cuda_wkv
                registry = sys.modules[type(model).__module__].RWKV7_WKV_FUNCTIONS
                real = registry["chunked"]
                tm_ = TrainableRwkv(model, ids, checkpointing=True)

                def grads_of(bt):
                    model.zero_grad(set_to_none=True)
                    c, z, owner, qidx = tm_.forward_batch([it[1] for it in bt], args.micro, 256, True)
                    metas, pairs = rows_of(bt, owner, qidx)
                    loss, wsum, _ = ft_loss(c, z, metas, pairs)
                    (loss * wsum).backward()
                    return float(loss.detach()), [None if p.grad is None else p.grad.detach().cpu() for p in model.parameters()]

                la, ga = grads_of(bs[1])
                install_cuda_wkv(model)
                try:
                    lb, gb = grads_of(bs[1]); model.zero_grad(set_to_none=True)
                    dot = na = nb = 0.0
                    for x, y in zip(ga, gb):
                        if x is not None and y is not None:
                            x, y = x.double(), y.double()
                            dot += float((x * y).sum()); na += float((x * x).sum()); nb += float((y * y).sum())
                    res["cuda_vs_chunked"] = {"loss_chunked": la, "loss_cuda": lb, "gradient_cosine": dot / (na * nb) ** 0.5,
                                              "gradient_relative_difference": ((na + nb - 2 * dot) / na) ** 0.5}
                    print("cuda_vs_chunked", json.dumps(res["cuda_vs_chunked"]), flush=True)
                    del ga, gb
                    run(v, TrainableRwkv(model, ids, checkpointing=True), args.micro, 256)
                finally:
                    registry["chunked"] = real
            elif v == "kcheck":              # is a difference between the two kernels the kernel's, or bf16 rounding noise?
                from j5ft.wkv_cuda import wkv_cuda
                mod = sys.modules[type(model).__module__]
                registry = mod.RWKV7_WKV_FUNCTIONS
                real = registry["chunked"]

                def chunk32(r, w_log, k, v_, kk, a, state, **kw):
                    with torch.autocast(device_type="cuda", enabled=False):
                        return mod.rwkv7_chunked(r, w_log, k, v_, kk, a, state, chunk_size=32)

                def grads_with(fn, amp, bt):
                    registry["chunked"] = fn
                    tm_ = TrainableRwkv(model, ids, amp=amp, checkpointing=True)
                    model.zero_grad(set_to_none=True)
                    c, z, owner, qidx = tm_.forward_batch([it[1] for it in bt], args.micro, 256, True)
                    metas, pairs = rows_of(bt, owner, qidx)
                    loss, wsum, _ = ft_loss(c, z, metas, pairs)
                    (loss * wsum).backward()
                    g = [None if p.grad is None else p.grad.detach().cpu() for p in model.parameters()]
                    model.zero_grad(set_to_none=True)
                    return float(loss.detach()), g

                def cmp(a, b):
                    dot = na = nb = 0.0
                    for x, y in zip(a[1], b[1]):
                        if x is not None and y is not None:
                            x, y = x.double(), y.double()
                            dot += float((x * y).sum()); na += float((x * x).sum()); nb += float((y * y).sum())
                    return {"loss_a": a[0], "loss_b": b[0], "gradient_cosine": dot / (na * nb) ** 0.5,
                            "gradient_relative_difference": ((na + nb - 2 * dot) / na) ** 0.5}

                res[v] = {}
                try:
                    for bi in (2, 3):
                        bt = bs[bi]
                        ref32 = grads_with(real, False, bt)
                        res[v][f"b{bi} fp32: cuda vs chunked"] = cmp(ref32, grads_with(wkv_cuda, False, bt))
                        res[v][f"b{bi} fp32: chunk 32 vs chunked"] = cmp(ref32, grads_with(chunk32, False, bt))
                        amp_ref = grads_with(real, True, bt)
                        res[v][f"b{bi} bf16: chunked again vs chunked"] = cmp(amp_ref, grads_with(real, True, bt))
                        res[v][f"b{bi} bf16: chunk 32 vs chunked"] = cmp(amp_ref, grads_with(chunk32, True, bt))
                        res[v][f"b{bi} bf16: cuda vs chunked"] = cmp(amp_ref, grads_with(wkv_cuda, True, bt))
                        res[v][f"b{bi} bf16 chunked vs fp32 chunked"] = cmp(ref32, amp_ref)
                        for k_ in [k_ for k_ in res[v] if k_.startswith(f"b{bi}")]:
                            print("kcheck", k_, json.dumps(res[v][k_]), flush=True)
                        save()
                finally:
                    registry["chunked"] = real
            elif v == "stub":                # the WKV function replaced by a few cheap operations of the same shapes:
                registry = sys.modules[type(model).__module__].RWKV7_WKV_FUNCTIONS       # what a free kernel would leave
                real = registry["chunked"]

                def stub(r, w_log, k, v_, kk, a, state, **kw):
                    out = r * w_log + k * v_ + kk * a
                    return out, state + out[:, -1].float().mean() * 0.0

                registry["chunked"] = stub
                try:
                    run(v, TrainableRwkv(model, ids, checkpointing=True), args.micro, 256)
                finally:
                    registry["chunked"] = real
        except torch.cuda.OutOfMemoryError:
            import traceback
            print("".join(traceback.format_exc().splitlines(True)[-14:]), flush=True)
            print(f"allocated {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB reserved {torch.cuda.memory_reserved() / 2 ** 30:.1f} GB peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
            res[v] = {"oom": True}; print(v, "OOM", flush=True); save()
            model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    fm.ANSWER_SPREAD = 1.5

    if not args.no_profile:
        from torch.profiler import ProfilerActivity, profile
        tm = TrainableRwkv(model, ids, checkpointing=True)
        bt = bs[1]; model.zero_grad(set_to_none=True)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            c, z, owner, qidx = tm.forward_batch([it[1] for it in bt], args.micro, 256, True)
            metas, pairs = rows_of(bt, owner, qidx)
            loss, wsum, _ = ft_loss(c, z, metas, pairs)
            (loss * wsum).backward(); sync()
        ka = prof.key_averages()
        for key in ("self_cuda_time_total", "self_cpu_time_total"):
            try:
                print(ka.table(sort_by=key, row_limit=22, max_name_column_width=44), flush=True)
            except Exception as e:                                   # the column names differ between torch versions
                print("profile table failed:", key, repr(e)[:200], flush=True)
        model.zero_grad(set_to_none=True)

    if not args.no_kernel:
        registry = sys.modules[type(model).__module__].RWKV7_WKV_FUNCTIONS
        wkv = registry["chunked"]; H, K = model.config.hidden_size // 64, 64
        res["kernel"] = {}
        for B, T in ((36, 256), (200, 48), (1, 8192)):
            x = [(torch.randn(B, T, H, K, device=dev) * 0.1).requires_grad_(True) for _ in range(6)]
            s0 = torch.zeros(B, H, K, K, device=dev, requires_grad=True)
            ts = []
            for rep in range(3):
                w_log = -0.6065306597126334 * torch.sigmoid(x[1]); kk = torch.nn.functional.normalize(x[4], dim=-1); a = torch.sigmoid(x[5])
                sync(); t0 = time.time()
                out, s1 = wkv(x[0], w_log, x[2], x[3], kk, a, s0)
                sync(); t1 = time.time()
                (out.sum() + s1.sum()).backward()
                sync(); ts.append((t1 - t0, time.time() - t1))
            res["kernel"][f"{B}x{T}"] = {"forward_ms": round(1e3 * ts[-1][0], 1), "backward_ms": round(1e3 * ts[-1][1], 1), "tokens": B * T,
                                         "x32_layers_fwd_bwd_s": round(32 * (2 * ts[-1][0] + ts[-1][1]), 2)}
            print("kernel", f"{B}x{T}", json.dumps(res["kernel"][f"{B}x{T}"]), flush=True); save()
    print("DIAG DONE", flush=True)


if __name__ == "__main__":
    main()
