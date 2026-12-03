"""Step 1 of the 2.9B plan, on the real model (GPU): does the training path read what the serving path reads, do the
forked gradients match, and how much memory and time does a micro-batch cost. Nothing is trained that is kept.

    python scripts/j5/ft/profile_ft.py --out runs/ft29-s1/profile.json [--micro 4096,8192,16384] [--long 16384,32768]

  parity     N questions of the S0 probe sample: bf16 model through the frozen path (what serving does) against the
             fp32 master weights under bf16 autocast through the training path. Reported: argmax agreement, mean
             probability difference per option, mean share of probability on the shown option codes (gate 0.90).
  gradient   two small batches: forked state against full sequences, under the training precision (cosine and
             relative difference of the whole gradient; the fp32 tiny-model test is the exact check, this one shows
             what bf16 autocast adds).
  static     memory after building the optimizer and the averaged weights and taking two real optimizer steps, and
             the seconds one step's bookkeeping takes (gradient scaling, clipping, optimizer, averaging).
  micro      for each micro-batch size, with and without gradient checkpointing: forward + loss + backward on real
             batches of the 1/10 corpus: tokens per second and peak memory, or "oom".
  long       one synthetic request of the given length (materials of the 1/10 corpus glued together), with
             checkpointing: peak memory and seconds, or "oom".
  flat       the micro-batch size of --flat-at read as full sequences instead of forked: the cost of the fallback.

`--tiny-ref-dir` runs the same code on the tiny random model (CPU): a flow test of this script only.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import numpy as np
import torch

from j5head.backbone import FrozenBackbone
from j5head.layout import Question, cue_code_ids, render_request
from j5head.loading import frozen_codes, load_backbone, resolve_revision
from j5head.metrics import softmax
from j5ft.data import Plan, line_offsets, rows_of, windows
from j5ft.evalft import read_split
from j5ft.loss import ft_loss
from j5ft.model import MODEL_29B, REV_29B, TrainableRwkv, prepare_trainable
from macjev.train.ema import EMA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_29B); ap.add_argument("--revision", default=REV_29B)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "pool-j5" / "head-corpus-v3")); ap.add_argument("--out", required=True)
    ap.add_argument("--micro", default="4096,8192,16384"); ap.add_argument("--long", default="16384,32768")
    ap.add_argument("--batches", type=int, default=6, help="micro-batches timed per setting (after one warm-up)")
    ap.add_argument("--parity", type=int, default=400); ap.add_argument("--flat-at", type=int, default=8192)
    ap.add_argument("--optim", default="adamw8bit", choices=["adamw8bit", "adamw"]); ap.add_argument("--ema-device", default="model")
    ap.add_argument("--max-tokens", type=int, default=34304)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None)
    ap.add_argument("--wkv", default="chunked", choices=["chunked", "cuda"], help="the WKV of the training path (j5ft.model.prepare_trainable)")
    ap.add_argument("--quick", action="store_true", help="skip the settings known not to fit (no checkpointing) and the full-sequence fallback")
    args = ap.parse_args()
    cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    gb = lambda: round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if cuda else None        # noqa: E731
    now_gb = lambda: round(torch.cuda.memory_allocated() / 2 ** 30, 1) if cuda else None         # noqa: E731
    sync = lambda: torch.cuda.synchronize() if cuda else None                                    # noqa: E731
    res = {"model": args.model, "gpu": torch.cuda.get_device_name(0) if cuda else None,
           "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1) if cuda else None}
    corpus = Path(args.corpus)

    def save():
        json.dump(res, open(args.out, "w"), indent=1)

    revision = "tiny-random" if args.tiny_ref_dir else resolve_revision(args.model, args.revision)
    t0 = time.time()
    model, enc = load_backbone(args.model, None if args.tiny_ref_dir else revision, args.device, args.tiny_ref_dir)
    codes, _ = frozen_codes(enc); ids = cue_code_ids(enc, codes, "paren")
    res.update(revision=revision, load_seconds=round(time.time() - t0, 1), params=sum(p.numel() for p in model.parameters()),
               weights_dtype=str(next(model.parameters()).dtype))
    print(f"loaded {res['params']:,} parameters in {res['load_seconds']}s ({res['weights_dtype']})", flush=True)

    # ---------------------------------------------------------------- parity: serving path vs training path
    every = max(1, 9469 // max(1, args.parity))
    kw = dict(every=every, max_tokens=args.max_tokens)
    probe = str(corpus / "s0_probe.jsonl")
    t0 = time.time()
    a = read_split(FrozenBackbone(model, taps=[model.config.num_hidden_layers], code_token_ids=ids), enc, codes, probe, **kw)
    t_frozen = time.time() - t0
    prepare_trainable(model, args.wkv); res["wkv"] = args.wkv
    tm = TrainableRwkv(model, ids, checkpointing=True)
    t0 = time.time(); model.eval()
    b = read_split(tm, enc, codes, probe, **kw)
    t_train = time.time() - t0; model.train()
    Pa, Pb = softmax(a["Z"], a["M"]), softmax(b["Z"], b["M"])
    mass = lambda e: float(np.mean([m["marker_mass"] for m in e["metas"]]))                      # noqa: E731
    res["parity"] = {"questions": len(Pa), "argmax_agreement": float((Pa.argmax(-1) == Pb.argmax(-1)).mean()),
                     "mean_abs_dp": float(np.abs(Pa - Pb).sum() / a["M"].sum()), "max_abs_dp": float(np.abs(Pa - Pb).max()),
                     "code_mass_serving": mass(a), "code_mass_training": mass(b),
                     "tokens_per_second_serving": round(a["tokens"] / t_frozen), "tokens_per_second_training_path": round(b["tokens"] / t_train),
                     "amp": tm.amp}
    print("parity", json.dumps(res["parity"]), flush=True); save()

    # ---------------------------------------------------------------- batches of the 1/10 corpus at a micro-batch size
    req_file = str(corpus / "mini.jsonl"); offsets = line_offsets(req_file)

    def batches_at(micro: int, n: int, n_requests: int = 1200):
        plan = Plan(requests=req_file, max_tokens=args.max_tokens, window=n_requests, limit_requests=n_requests, micro_tokens=micro,
                    ans_tokens=micro, max_unit_tokens=min(args.max_tokens, 2 * micro))
        bs = next(iter(windows(plan, offsets, enc, codes)))[3]
        tok = lambda b: sum(it[1].n_tokens_forked for it in b)                                    # noqa: E731
        return sorted(bs, key=tok, reverse=True)[:n], tok

    def run_batch(tm_, batch, micro: int, fork: bool = True):
        c, z, owner, qidx = tm_.forward_batch([it[1] for it in batch], micro, 256, fork)
        metas, pairs = rows_of(batch, owner, qidx)
        loss, wsum, _ = ft_loss(c, z, metas, pairs)
        (loss * wsum).backward()
        return float(loss.detach()), wsum

    # ---------------------------------------------------------------- gradient: fork vs full sequences, training precision
    small, _ = batches_at(2048, 2, 300)
    grads = {}
    for fork in (True, False):
        model.zero_grad(set_to_none=True)
        losses = [run_batch(tm, bt, 2048, fork)[0] for bt in small]
        grads[fork] = ([p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()], losses)
    dot = na = nb = 0.0
    for ga, gb_ in zip(grads[True][0], grads[False][0]):
        if ga is None or gb_ is None:
            continue
        ga, gb_ = ga.double(), gb_.double()
        dot += float((ga * gb_).sum()); na += float((ga * ga).sum()); nb += float((gb_ * gb_).sum())
    res["gradient_fork_vs_full"] = {"cosine": dot / max((na * nb) ** 0.5, 1e-30), "relative_difference": ((na + nb - 2 * dot) / max(nb, 1e-30)) ** 0.5,
                                    "loss_fork": grads[True][1], "loss_full": grads[False][1]}
    del grads; model.zero_grad(set_to_none=True)
    print("gradient", json.dumps(res["gradient_fork_vs_full"]), flush=True); save()

    # ---------------------------------------------------------------- static memory and the cost of a step's bookkeeping
    decay = [p for n, p in model.named_parameters() if n.endswith(".weight") and p.squeeze().ndim >= 2]
    plain = [p for n, p in model.named_parameters() if not (n.endswith(".weight") and p.squeeze().ndim >= 2)]
    groups = [{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}]
    if args.optim == "adamw8bit" and cuda:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, lr=1e-9, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW(groups, lr=1e-9, betas=(0.9, 0.95))
    before = now_gb()
    ema = EMA(model, 0.999, True, device=args.ema_device)
    secs = []
    for bt in small:                                       # lr 1e-9: the weights practically stay where they are
        model.zero_grad(set_to_none=True)
        _, wsum = run_batch(tm, bt, 2048)
        sync(); t0 = time.time()
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(wsum)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step(); ema.update(model); sync()
        secs.append(time.time() - t0)
    res["static"] = {"weights_fp32_gb": before, "after_optimizer_and_average_gb": now_gb(), "step_bookkeeping_seconds": round(float(np.mean(secs)), 2),
                     "grad_norm": gn, "optimizer": type(opt).__name__, "average_on": args.ema_device}
    print("static", json.dumps(res["static"]), flush=True); save()

    # ---------------------------------------------------------------- micro-batch size x checkpointing
    def timed(tm_, bs, micro, fork=True):
        try:
            if cuda:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model.zero_grad(set_to_none=True)
            run_batch(tm_, bs[0], micro, fork); sync()                    # warm-up
            t0, n_tok = time.time(), 0
            for bt in bs[1:]:
                run_batch(tm_, bt, micro, fork); n_tok += sum(it[1].n_tokens_forked for it in bt)
            sync()
            return {"tokens_per_second": round(n_tok / max(time.time() - t0, 1e-9)), "peak_gb": gb(), "batches": len(bs) - 1,
                    "mean_batch_tokens": round(n_tok / max(1, len(bs) - 1)), "mean_batch_requests": round(float(np.mean([len(bt) for bt in bs[1:]])), 1)}
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.empty_cache()
            return {"oom": True, "peak_gb": gb()}

    res["micro"] = {}
    for micro in [int(x) for x in args.micro.split(",") if x]:
        bs, _ = batches_at(micro, args.batches + 1)
        for cp in ((True,) if args.quick else (True, False)):
            r = timed(TrainableRwkv(model, ids, checkpointing=cp), bs, micro)
            res["micro"][f"{micro}|{'checkpointing' if cp else 'plain'}"] = r
            print(f"micro {micro:>6} {'checkpointing' if cp else 'plain':13s} {json.dumps(r)}", flush=True); save()
    if not args.quick:
        bs, _ = batches_at(args.flat_at, args.batches + 1)
        res["flat"] = {str(args.flat_at): timed(tm, bs, args.flat_at, fork=False)}
        print(f"full sequences at {args.flat_at}: {json.dumps(res['flat'])}  (their token count is the forked one: compare the seconds)", flush=True); save()

    # ---------------------------------------------------------------- one long request
    res["long"] = {}
    states = []
    with open(req_file, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if 200 <= r["n_tok_state"] <= 1500:
                states.append((r["state"], r["n_tok_state"], r["questions"][0]))
            if len(states) >= 400:
                break
    for target in [int(x) for x in args.long.split(",") if x]:
        text, n = [], 0
        for s, k, _ in states:
            if n + k > target - 400:
                break
            text.append(s); n += k
        q = states[0][2]
        rr = render_request("\n".join(text), [Question(q["ins"], q["options"], q["perm"], ordered=q["qtype"] == "score")], codes, enc,
                            "qfirst", "paren", args.max_tokens)
        item = ({"rid": f"long{target}", "questions": [q]}, rr, [(0, False)])
        try:
            if cuda:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model.zero_grad(set_to_none=True); sync(); t0 = time.time()
            run_batch(tm, [item], target); sync()
            r = {"tokens": rr.n_tokens_forked, "seconds": round(time.time() - t0, 2), "peak_gb": gb(), "over_limit": rr.over_limit}
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.empty_cache()
            r = {"tokens": rr.n_tokens_forked, "oom": True, "peak_gb": gb()}
        res["long"][str(target)] = r
        print(f"long {target:>6} {json.dumps(r)}", flush=True); save()
    print("PROFILE DONE")


if __name__ == "__main__":
    main()
