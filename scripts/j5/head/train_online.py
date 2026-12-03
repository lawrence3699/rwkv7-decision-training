"""Train the output block ONLINE: the frozen backbone runs under no_grad and its features go straight into the head.

Use this for the full `core` tier, where a feature cache would not fit on a Colab disk. Several head levels are
trained behind the same backbone pass (the pass is nearly all of the cost):

    python scripts/j5/head/train_online.py --revision <commit> --requests data/pool-j5/head-corpus-v2/core.jsonl \
        --dev /content/cache/dev --sel /content/cache/sel --gate /content/cache/gate /content/cache/long \
        --cal /content/cache/cal --reversed /content/cache/dev-rev /content/cache/sel-rev \
        --modes fold,final,set --epochs 1 --solo-share 0.5 \
        --out /content/runs/core-e1 --mirror /content/drive/MyDrive/j5/runs/core-e1

What differs from train_cached.py
  - a new option order for every pass after the first, and for a share of the requests a SECOND order of the same
    question in the same batch (one more fork of the same state) with a consistency loss between the two;
  - a share of the multi-question requests is rendered one question per request (--solo-share), a different share
    in every pass;
  - checkpoint + resume at window boundaries (Colab sessions end after about a day and can be pre-empted): a resumed
    run continues with exactly the batches, learning rate and dropout masks of an uninterrupted one;
  - evaluation runs on cached features of the evaluation splits: extract them once with the same --layout / --cue
    and with taps that include this run's --taps / --opt-taps.
The splits have the same roles as in train_cached.py (dev + sel: selection; sel: shrink and fallback buckets;
cal: temperatures; gate: reported only), decided by the same code (j5head.evalkit.finalize).
`--tiny-ref-dir` swaps in a tiny random model for a CPU smoke test.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, queue, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import numpy as np
import torch
from extract_features import batches, is_solo, load_model, split_request
from j5head.backbone import FrozenBackbone, stack_features
from j5head.cache import Cache, pull, push
from j5head.evalkit import N_CODES, cache_signature, finalize, head_logits, open_eval, print_summary, selection_score
from j5head.heads import MODES, QTYPES, SET_MODES, OutputBlock, consistency_loss, output_block_loss, targets_from
from j5head.layout import (CTX_LIMIT, CUES, DEFAULT_CUE, DEFAULT_OPTION_RULE, LAYOUTS, OPTION_RULES, Question, anchor_last,
                           cue_code_ids, render_answer, render_request)
from j5head.loading import DEFAULT_MODEL, frozen_codes, scale_taps

# a run can only be resumed with these unchanged: they decide the batches, the weights or the schedule
RESUME_KEYS = ("model", "requests", "layout", "cue", "opt_rule", "taps", "opt_taps", "modes", "d", "depth", "dropout", "tap_mix",
               "code_emb", "epochs", "lr", "lr_fold", "wd", "warmup", "kl_weight", "ordinal_weight", "smoothing",
               "drop_soft_sources", "pair_share", "pair_share_2opt", "consistency", "solo_share", "max_tokens", "min_questions", "ema",
               "window", "max_pre_tokens", "max_ans_tokens", "max_seqs", "limit_requests", "seed", "dev", "sel")


def line_offsets(path: str) -> np.ndarray:
    """Byte offset of every request line (cached next to the file), so a window can be read without a full scan."""
    idx = Path(path + ".offsets.npy")
    if idx.exists() and idx.stat().st_mtime >= Path(path).stat().st_mtime:
        return np.load(idx)
    offs, pos = [], 0
    with open(path, "rb") as f:
        for line in f:
            offs.append(pos); pos += len(line)
    arr = np.asarray(offs, dtype=np.int64)
    try:
        np.save(idx, arr)
    except OSError:
        pass
    return arr


def _h64(*parts: str) -> int:
    return int.from_bytes(hashlib.blake2b("\x1f".join(parts).encode(), digest_size=8).digest(), "big")


def order_for(q: dict, salt: str | None) -> list[int]:
    """Deterministic option order (salt None = the order stored in the corpus); ordinal scales are never shuffled."""
    idx = list(range(len(q["options"])))
    if q["qtype"] == "score":
        return idx
    if salt is None:
        return anchor_last(q["options"], q["perm"])
    return anchor_last(q["options"], sorted(idx, key=lambda i: _h64("perm", salt, q["id"], str(i))))


def windows(args, offsets, enc, codes, start_epoch: int, start_window: int):
    """Yields (epoch, window, n_windows, batches, counts). A batch is a list of (unit, RenderedRequest, rows);
    unit = {"rid", "questions"}; rows[i] = (question index, is_second_order) describes answer block i."""
    n = len(offsets) if not args.limit_requests else min(args.limit_requests, len(offsets))
    with open(args.requests, "rb") as f:
        for epoch in range(start_epoch, math.ceil(args.epochs)):
            order = np.random.default_rng([args.seed, epoch]).permutation(len(offsets))[:n]
            n_used = n if epoch + 1 <= args.epochs else int(round((args.epochs - epoch) * n))
            n_win = math.ceil(n_used / args.window)
            for w in range(start_window if epoch == start_epoch else 0, n_win):
                items, counts = [], {"requests": 0, "over_limit_units": 0, "questions_with_more_options_than_codes": 0}
                for off in sorted(offsets[order[w * args.window:min((w + 1) * args.window, n_used)]].tolist()):
                    f.seek(off); req = json.loads(f.readline()); counts["requests"] += 1
                    for rid, qd in split_request(req, is_solo(f"{req['rid']}|e{epoch}", args.solo_share)):
                        keep = [q for q in qd if len(q["options"]) <= len(codes)]
                        counts["questions_with_more_options_than_codes"] += len(qd) - len(keep)
                        if not keep:
                            continue
                        qs = [Question(q["ins"], q["options"], order_for(q, None if epoch == 0 else f"e{epoch}"),
                                       ordered=q["qtype"] == "score") for q in keep]
                        rr = render_request(req["state"], qs, codes, enc, args.layout, args.cue, args.max_tokens or None,
                                            args.opt_rule)
                        if rr.over_limit:                    # longer than the trained context in every layout: not trained on
                            counts["over_limit_units"] += 1
                            continue
                        rows = [(i, False) for i in range(len(qs))]
                        whole = _h64("pair", str(epoch), rid) / 2.0 ** 64 < args.pair_share
                        for i, q in enumerate(keep):
                            if q["qtype"] == "score" or len(q["options"]) < 2:
                                continue
                            # two-option questions get their own (higher) share: the stock model prefers the first
                            # option there, and a second order costs one short answer block
                            two = len(q["options"]) == 2 and \
                                _h64("pair2", str(epoch), rid, q["id"]) / 2.0 ** 64 < args.pair_share_2opt
                            if not (whole or two):
                                continue
                            alt = order_for(q, f"alt{epoch}")
                            if alt == qs[i].perm:            # same order twice teaches nothing: mirror it instead
                                alt = anchor_last(q["options"], alt[::-1])
                            if alt == qs[i].perm:
                                continue
                            rr.answers.append(render_answer(Question(q["ins"], q["options"], alt), codes, enc, args.cue,
                                                            args.opt_rule))
                            rows.append((i, True))
                        items.append(({"rid": rid, "questions": keep}, rr, rows))
                bs = list(batches(items, args.max_pre_tokens, args.max_ans_tokens, args.max_seqs))
                np.random.default_rng([args.seed, epoch, w]).shuffle(bs)
                yield epoch, w, n_win, bs, counts


def prefetch(gen, depth: int = 2):
    """Tokenise the next windows in a background thread while the GPU works on the current one."""
    q: queue.Queue = queue.Queue(maxsize=depth); end = object()

    def run():
        try:
            for x in gen:
                q.put(x)
            q.put(end)
        except BaseException as e:                         # surfaces in the training loop
            q.put(e)

    threading.Thread(target=run, daemon=True).start()
    while True:
        x = q.get()
        if x is end:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


def targets(metas, K: int, smoothing: float, dev):
    hard, soft = targets_from([m["gold"] for m in metas], [m["soft"] for m in metas], [m["perm"] for m in metas], K, smoothing)
    qtype = torch.tensor([QTYPES[m["qtype"]] for m in metas], device=dev)
    weight = torch.tensor([m["weight"] for m in metas], device=dev)
    return hard.to(dev), soft.to(dev), qtype, weight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="commit hash of the model repo, or 'latest' to pin the current one")
    ap.add_argument("--requests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", default=None, help="durable copy of checkpoints and reports (mounted Drive / bucket)")
    ap.add_argument("--dev", nargs="*", default=[], help="feature caches of seen-source dev sets: checkpoint selection")
    ap.add_argument("--sel", nargs="*", default=[], help="held-out half 1: selection, shrink, fallback buckets")
    ap.add_argument("--gate", nargs="*", default=[], help="held-out half 2 (and the long slice): reported only")
    ap.add_argument("--cal", default=None, help="feature cache of the calibration set: temperatures")
    ap.add_argument("--reversed", nargs="*", default=[], help="caches named <split>-rev: the same questions, mirrored option order")
    ap.add_argument("--layout", default="qfirst", choices=LAYOUTS); ap.add_argument("--cue", default=DEFAULT_CUE, choices=list(CUES))
    ap.add_argument("--opt-rule", default=DEFAULT_OPTION_RULE, choices=OPTION_RULES, help="which part of an option text is displayed")
    ap.add_argument("--taps", default="8,16,20,24,28,32"); ap.add_argument("--opt-taps", default="24,32")
    ap.add_argument("--modes", default="fold,final,set", help="head levels trained side by side behind one backbone pass")
    ap.add_argument("--d", type=int, default=1024); ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--tap-mix", default="mix", choices=["mix", "cat"])
    ap.add_argument("--code-emb", action="store_true")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--lr-fold", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--kl-weight", type=float, default=0.7); ap.add_argument("--ordinal-weight", type=float, default=0.2)
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--drop-soft-sources", default="", help="comma list, e.g. jev-1.14,jev-1.13-thirdparty: ignore these teachers")
    ap.add_argument("--pair-share", type=float, default=0.25, help="share of requests whose questions are also shown in a second option order")
    ap.add_argument("--pair-share-2opt", type=float, default=1.0,
                    help="share of two-option questions that are also shown in the other order (on top of --pair-share)")
    ap.add_argument("--consistency", type=float, default=0.5, help="weight of the two-order consistency loss")
    ap.add_argument("--solo-share", type=float, default=0.5, help="share of multi-question requests rendered one question per request")
    ap.add_argument("--max-tokens", type=int, default=CTX_LIMIT, help="trained context: longer renderings fall back to a shorter layout, else are skipped")
    ap.add_argument("--min-questions", type=int, default=128, help="accumulate gradients until a step has seen this many questions")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--window", type=int, default=4000, help="requests per window (shuffle / checkpoint unit)")
    ap.add_argument("--eval-every", type=int, default=8, help="windows"); ap.add_argument("--save-every", type=int, default=4, help="windows")
    # padded tokens / sequences per backbone pass; unmeasured on the 7.2B model: set them from the S0 memory probe
    ap.add_argument("--max-pre-tokens", type=int, default=64000); ap.add_argument("--max-ans-tokens", type=int, default=16000)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--limit-requests", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pull(args.mirror, out)
    torch.manual_seed(args.seed)

    model, enc, revision = load_model(args)
    dev = next(model.parameters()).device
    n_layers, hidden = model.config.num_hidden_layers, model.config.hidden_size
    taps = [int(x) for x in args.taps.split(",")]; opt_taps = [int(x) for x in args.opt_taps.split(",")]
    if args.tiny_ref_dir:                                # same mapping as extract_features.py
        taps, opt_taps = scale_taps(taps, n_layers), scale_taps(opt_taps, n_layers)
    modes = [m for m in args.modes.split(",") if m]
    if not modes or any(m not in MODES for m in modes):
        raise SystemExit(f"--modes takes a comma list of {', '.join(MODES)}")
    if "fold" in modes and taps[-1] != n_layers:
        raise SystemExit("the 'fold' level corrects the LM head, which reads the top layer: the last entry of --taps "
                         "must be the number of layers")
    all_taps = sorted(set(taps) | set(opt_taps))
    fi, oi = [all_taps.index(t) for t in taps], [all_taps.index(t) for t in opt_taps]
    codes, _ = frozen_codes(enc)                         # aborts unless the tokenizer reproduces the frozen code table
    bb = FrozenBackbone(model, taps=all_taps, code_token_ids=cue_code_ids(enc, codes, args.cue))
    need_opts = any(m in SET_MODES for m in modes)
    want = ("code_logits", "final", "opts") if need_opts else ("code_logits", "final")

    # ---------------------------------------------------------------- evaluation caches (may hold more taps than this run reads)
    kw = {"load_opts": need_opts, "final_taps": taps, "opt_taps": opt_taps if need_opts else None}
    ev = open_eval(args.dev, args.sel, args.gate, dev, **kw)
    try:
        cal = Cache(args.cal, **kw) if args.cal else None
        rev = {Path(p).name: Cache(p, **kw) for p in args.reversed}
    except ValueError as e:
        raise SystemExit(f"a requested tap is not in a calibration / reversed cache ({e})")
    mine = (args.model, revision, args.layout, args.cue, args.opt_rule)
    for name, c in [(e["name"], e["cache"]) for e in ev] + ([("cal", cal)] if cal else []) + list(rev.items()):
        if cache_signature(c, taps=False) != mine:
            raise SystemExit(f"cache '{name}' was extracted with {cache_signature(c, taps=False)}, this run uses {mine}")
    can_select = any(e["role"] in ("dev", "sel") for e in ev)

    heads = {m: OutputBlock(hidden=hidden, n_taps_final=len(taps), n_taps_opt=len(opt_taps), d=args.d, n_codes=N_CODES, mode=m,
                            depth=args.depth, dropout=args.dropout, tap_mix=args.tap_mix, code_emb=args.code_emb).to(dev)
             for m in modes}
    emas = {m: copy.deepcopy(h).eval().requires_grad_(False) for m, h in heads.items()}
    base_lr = {m: args.lr_fold if m == "fold" else args.lr for m in modes}
    opts_ = {}
    for m, h in heads.items():
        decay = [p for p in h.parameters() if p.ndim > 1]; plain = [p for p in h.parameters() if p.ndim <= 1]
        opts_[m] = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": plain, "weight_decay": 0.0}], lr=base_lr[m])
    drop = set(filter(None, args.drop_soft_sources.split(",")))

    offsets = line_offsets(args.requests)
    n_req = len(offsets) if not args.limit_requests else min(args.limit_requests, len(offsets))
    total_req = max(1, int(round(args.epochs * n_req)))
    st = {"epoch": 0, "window": 0, "steps": 0, "requests": 0, "questions": 0, "tokens": 0, "seconds": 0.0,
          "skipped_oom": 0, "over_limit_units": 0, "questions_with_more_options_than_codes": 0, "best": {}}
    settings = {**{k: getattr(args, k) for k in RESUME_KEYS}, "revision": revision}
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=dev, weights_only=True)
        diff = sorted(k for k in settings if ck["settings"].get(k) != settings[k])
        if diff:
            raise SystemExit(f"{ckpt} was written with different settings ({', '.join(diff)}): use a new --out")
        for m in modes:
            heads[m].load_state_dict(ck["heads"][m]); emas[m].load_state_dict(ck["emas"][m]); opts_[m].load_state_dict(ck["opts"][m])
        st = ck["st"]
        print(f"resumed at epoch {st['epoch']} window {st['window']} ({st['requests']:,} requests done)", flush=True)

    def lr_scale() -> float:
        p = min(1.0, st["requests"] / total_req)
        return min(1.0, (p + 1e-9) / max(args.warmup, 1e-9)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def step_now(acc_w: float):
        scale = lr_scale()
        for m in modes:
            for p in heads[m].parameters():
                if p.grad is not None:
                    p.grad.div_(acc_w)
            torch.nn.utils.clip_grad_norm_(heads[m].parameters(), 1.0)
            for g in opts_[m].param_groups:
                g["lr"] = base_lr[m] * scale
            opts_[m].step(); opts_[m].zero_grad(set_to_none=True)
            d = min(args.ema, (1 + st["steps"]) / (10 + st["steps"]))
            with torch.no_grad():
                for pe, p in zip(emas[m].parameters(), heads[m].parameters()):
                    pe.mul_(d).add_(p.detach(), alpha=1 - d)
        st["steps"] += 1

    def evaluate(tag: str) -> dict:
        """Selection score (dev + sel) of every level's averaged weights; the best ones so far are kept on disk."""
        res = {}
        for m in modes:
            sc = selection_score(ev, head_logits(emas[m], ev, m in SET_MODES, dev))
            res[m] = round(100 * sc[0], 3)
            print(f"  eval {tag} [{m}] composite {100 * sc[0]:.2f} | macro NLL {-sc[1]:.4f}", flush=True)
            if m not in st["best"] or tuple(sc) > tuple(st["best"][m]["score"]):
                st["best"][m] = {"score": list(sc), "at": tag, "steps": st["steps"]}
                tmp = out / f"best_{m}.pt.tmp"
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in emas[m].state_dict().items()}, "at": tag}, tmp)
                os.replace(tmp, out / f"best_{m}.pt"); push(out, args.mirror, [f"best_{m}.pt"])
        return res

    def save_ckpt():
        tmp = out / "ckpt.pt.tmp"
        torch.save({"heads": {m: h.state_dict() for m, h in heads.items()}, "emas": {m: h.state_dict() for m, h in emas.items()},
                    "opts": {m: o.state_dict() for m, o in opts_.items()}, "st": st, "settings": settings}, tmp)
        os.replace(tmp, ckpt); push(out, args.mirror, ["ckpt.pt", "train_log.jsonl", "skipped.jsonl"])

    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    skipped_log = open(out / "skipped.jsonl", "a", encoding="utf-8")
    print(f"requests/pass {n_req:,} | passes {args.epochs} | heads " +
          ", ".join(f"{m} {h.n_trainable():,}" for m, h in heads.items()), flush=True)
    for epoch, w, n_win, bs, counts in prefetch(windows(args, offsets, enc, codes, st["epoch"], st["window"])):
        t_win, tok_win = time.time(), 0
        torch.manual_seed(_h64("window", str(args.seed), str(epoch), str(w)) % (2 ** 62))   # dropout: the same after a resume
        acc_q, acc_w, run_loss = 0, 0.0, {m: [0.0, 0.0] for m in modes}
        for batch in bs:
            feats, skipped = bb.read_safe([it[1] for it in batch], want=want, to_cpu=False, skip_single=True,
                                          max_ans_tokens=args.max_ans_tokens, max_seqs=args.max_seqs)
            for i in skipped:                               # did not fit in memory even alone: logged, never silent
                unit, rr, _ = batch[i]
                skipped_log.write(json.dumps({"rid": unit["rid"], "epoch": epoch, "window": w, "preamble_tokens": len(rr.preamble),
                                              "longest_tokens": rr.longest, "answer_blocks": len(rr.answers)}) + "\n")
            skipped_log.flush(); st["skipped_oom"] += len(skipped)
            if not feats:
                continue
            metas, pair_key = [], {}
            for f in feats:
                unit, rr, rows = batch[f.req]
                qi, second = rows[f.q]; q = unit["questions"][qi]
                soft = None if q.get("soft_source") in drop else q.get("soft")
                metas.append({"gold": q.get("gold") or [], "soft": soft, "perm": rr.answers[f.q].perm, "qtype": q["qtype"],
                              "weight": float(q.get("weight") or 1.0)})
                pair_key.setdefault((f.req, qi), [None, None])[int(second)] = len(metas) - 1
            pairs = [(a, b) for a, b in pair_key.values() if a is not None and b is not None]
            z0, final, mask, opts = stack_features(feats, fi, oi, need_opts, dev)
            hard, soft_t, qtype, weight = targets(metas, z0.shape[1], args.smoothing, dev)
            tok_win += sum(batch[i][1].n_tokens_forked for i in {f.req for f in feats})
            del feats
            wsum = float(weight.sum())
            for m in modes:
                heads[m].train()
                logits = heads[m](z0, final, qtype, mask, opts if m in SET_MODES else None)
                loss = output_block_loss(logits, hard, soft_t, qtype, weight, args.kl_weight, args.ordinal_weight)
                if pairs and args.consistency:
                    ia, ib = [a for a, _ in pairs], [b for _, b in pairs]
                    loss = loss + args.consistency * consistency_loss(logits[ia], logits[ib], [metas[i]["perm"] for i in ia],
                                                                      [metas[i]["perm"] for i in ib])
                (loss * wsum).backward()                   # summed here, divided by the accumulated weight at the step
                run_loss[m][0] += loss.item() * wsum; run_loss[m][1] += wsum
            acc_q += len(metas); acc_w += wsum; st["questions"] += len(metas)
            if acc_q >= args.min_questions:
                step_now(acc_w); acc_q, acc_w = 0, 0.0
        if acc_q:                                          # a window always ends on a step: a checkpoint holds everything
            step_now(acc_w)
        dt = time.time() - t_win
        st["requests"] += counts["requests"]; st["tokens"] += tok_win; st["seconds"] += dt
        st["over_limit_units"] += counts["over_limit_units"]
        st["questions_with_more_options_than_codes"] += counts["questions_with_more_options_than_codes"]
        st["epoch"], st["window"] = (epoch, w + 1) if w + 1 < n_win else (epoch + 1, 0)
        rec = {"epoch": epoch, "window": w, "of": n_win, "steps": st["steps"], "requests": st["requests"],
               "questions": st["questions"], "tokens": st["tokens"], "tokens_per_second": round(tok_win / max(dt, 1e-9)),
               "lr_scale": round(lr_scale(), 4), "skipped_oom": st["skipped_oom"], "over_limit_units": st["over_limit_units"],
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if torch.cuda.is_available() else None,
               "loss": {m: round(v[0] / max(v[1], 1e-9), 4) for m, v in run_loss.items()}}
        last = w + 1 == n_win
        if can_select and ((w + 1) % args.eval_every == 0 or last):
            rec["composite"] = evaluate(f"e{epoch}w{w}")
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        if (w + 1) % args.save_every == 0 or last:
            save_ckpt()
    save_ckpt()

    # ---------------------------------------------------------------- per level: the weights that ship, and their report
    for m in modes:
        use_opts = m in SET_MODES
        bp = out / f"best_{m}.pt"
        if m in st["best"] and bp.exists():               # best evaluation of the averaged weights (the last one included)
            emas[m].load_state_dict(torch.load(bp, map_location=dev, weights_only=True)["state_dict"])
        res = {"mode": m, "args": vars(args), "layout": args.layout, "cue": args.cue, "opt_rule": args.opt_rule,
               "model": args.model, "revision": revision,
               "trainable_params": heads[m].n_trainable(), "steps": st["steps"], "backbone_tokens": st["tokens"],
               "train_seconds": round(st["seconds"], 1), "selection": st["best"].get(m) or "last averaged weights (no evaluation caches)",
               "skipped_oom": st["skipped_oom"], "over_limit_units": st["over_limit_units"],
               "questions_with_more_options_than_codes": st["questions_with_more_options_than_codes"]}
        res.update(finalize(emas[m], ev, cal, rev, use_opts, dev, args.seed))
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in emas[m].state_dict().items()}, "head": emas[m].config(),
                    "mode": m, "hidden": hidden, "taps": taps, "opt_taps": opt_taps if use_opts else None,
                    "layout": args.layout, "cue": args.cue, "opt_rule": args.opt_rule, "n_layers": n_layers,
                    "model": args.model, "revision": revision, "args": vars(args)}, out / f"output_block_{m}.pt")
        json.dump(res, open(out / f"report_{m}.json", "w"), indent=1)
        push(out, args.mirror, [f"output_block_{m}.pt", f"report_{m}.json"])
        print_summary(res, tag=f"[{m}] ")


if __name__ == "__main__":
    main()
