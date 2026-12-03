"""Train / evaluate the output block on cached features. The backbone is not loaded here.

    python scripts/j5/head/train_cached.py --mode fold --train /content/cache/mini --train-alt /content/cache/mini-rev \
        --dev /content/cache/dev --sel /content/cache/sel --gate /content/cache/gate --cal /content/cache/cal \
        --reversed /content/cache/dev-rev /content/cache/sel-rev --out runs/head/fold-s0 --seed 0

Levels (--mode):
    zero      no training: the untouched readout (the S0 baseline of every table)
    probe     LayerNorm + Linear on ONE tap (--final-taps 20): how much of the answer is readable at that layer
    fold      a correction of the 255 option-code rows of the LM head; can be merged into the stock weights
    final     several taps at the answer position -> MLP
    set       final + the vector at the end of every option (DeepSets);  set_attn = the attention comparison arm

Which split does what:
    --dev   seen sources      checkpoint selection, together with
    --sel   held-out half 1   checkpoint selection, then shrink factor and per-bucket fallback to the stock readout
    --cal                     temperatures (fitted on one half, accepted only if they help on the other half)
    --gate  held-out half 2   reported only: nothing is ever chosen on it

`--train-alt` is a second cache of the SAME training questions in another option order (extract it with
`--perm reverse`): a share of every batch is also shown in that order, with a consistency loss between the two.
`--reversed` are caches of evaluation splits with mirrored option order (named <split>-rev): order agreement.
`--drop-soft-sources jev-1.14,jev-1.13-thirdparty` trains without the Jev teachers' soft labels.
`--train-share 0.25` trains on a quarter of the training requests (nested subsets: 0.25 is inside 0.5) with the
step count of the full set, so runs differ in the amount of data only: the learning curve that decides whether a
pass over the full corpus is worth its cost.

Resumable: `ckpt.pt` is written at every evaluation (and every --ckpt-every steps); a rerun with the same settings
continues from it and ends in exactly the same weights as an uninterrupted run. `--mirror` keeps a copy elsewhere.
"""
from __future__ import annotations
import argparse, json, math, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from j5head.cache import Cache, pull, push
from j5head.evalkit import N_CODES, cache_signature, collate, finalize, head_logits, open_eval, print_summary, selection_score
from j5head.heads import MODES, SET_MODES, OutputBlock, consistency_loss, output_block_loss
from j5head.layout import text_hash

RESUME_KEYS = ("train", "train_alt", "mode", "d", "depth", "dropout", "tap_mix", "code_emb", "no_residual", "final_taps",
               "opt_taps", "epochs", "bs", "max_cells", "lr", "wd", "warmup", "kl_weight", "ordinal_weight", "smoothing",
               "drop_soft_sources", "train_share", "train_drop_families", "boost_categories", "boost", "pair_share", "pair_share_2opt", "consistency", "avg_last", "eval_every", "seed", "dev", "sel")


def taps_arg(s: str | None) -> list[int] | None:
    return [int(x) for x in s.split(",")] if s else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"); ap.add_argument("--train-alt", default=None, help="the same training questions in another option order")
    ap.add_argument("--dev", nargs="+", required=True, help="seen-source dev caches: checkpoint selection")
    ap.add_argument("--sel", nargs="*", default=[], help="held-out half 1: selection, shrink, fallback buckets")
    ap.add_argument("--gate", nargs="*", default=[], help="held-out half 2 (and the long slice): reported only")
    ap.add_argument("--cal", default=None, help="calibration cache: temperatures")
    ap.add_argument("--reversed", nargs="*", default=[], help="caches named <split>-rev: the same questions, mirrored option order")
    ap.add_argument("--mode", default="fold", choices=["zero", *MODES])
    ap.add_argument("--d", type=int, default=1024); ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--tap-mix", default="mix", choices=["mix", "cat"])
    ap.add_argument("--code-emb", action="store_true"); ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--final-taps", default=None, help="subset of the cache's taps, e.g. 20,24,28,32 (default: all)")
    ap.add_argument("--opt-taps", default=None, help="subset of the cache's option taps (default: all)")
    ap.add_argument("--epochs", type=float, default=3.0); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-cells", type=int, default=32768, help="cap on questions x options in one batch")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 for fold, 3e-4 otherwise")
    ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--kl-weight", type=float, default=0.7); ap.add_argument("--ordinal-weight", type=float, default=0.2)
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--drop-soft-sources", default="", help="comma list, e.g. jev-1.14,jev-1.13-thirdparty: ignore these teachers")
    ap.add_argument("--train-share", type=float, default=1.0, help="share of the training requests used (learning curve)")
    ap.add_argument("--train-drop-families", default="", help="comma list of task families left out of training, e.g. jevdistill,procedural")
    ap.add_argument("--boost-categories", default="", help="regular expression (case-insensitive) on the task category: these questions weigh --boost times more")
    ap.add_argument("--boost", type=float, default=1.0)
    ap.add_argument("--pair-share", type=float, default=0.25); ap.add_argument("--consistency", type=float, default=0.5)
    ap.add_argument("--pair-share-2opt", type=float, default=1.0,
                    help="share of two-option questions that are also shown in the other order (the rest use --pair-share)")
    ap.add_argument("--avg-last", type=int, default=4); ap.add_argument("--eval-every", type=int, default=0, help="steps; 0 = 12 evaluations per run")
    ap.add_argument("--ckpt-every", type=int, default=0, help="extra checkpoints between evaluations (steps)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mirror", default=None, help="durable copy of ckpt.pt / output_block.pt / report.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pull(args.mirror, out)
    use_opts = args.mode in SET_MODES
    if args.lr is None:
        args.lr = 1e-4 if args.mode == "fold" else 3e-4
    kw = {"load_opts": use_opts, "final_taps": taps_arg(args.final_taps), "opt_taps": taps_arg(args.opt_taps)}

    def open_cache(path):
        try:
            return Cache(path, **kw)
        except ValueError as e:
            raise SystemExit(f"{path}: a requested tap is not in this cache ({e})")

    signature = lambda c: cache_signature(c, taps=args.mode != "zero", opts=use_opts)

    # ---------------------------------------------------------------- evaluation sets (stock readout computed once)
    ev = open_eval(args.dev, args.sel, args.gate, args.device, **kw)
    train = alt = None
    if args.mode != "zero":
        if not args.train:
            raise SystemExit("--train is required unless --mode zero")
        train = open_cache(args.train)
        alt = open_cache(args.train_alt) if args.train_alt else None
    cal = open_cache(args.cal) if args.cal else None
    rev = {Path(p).name: open_cache(p) for p in args.reversed}
    ref = train or ev[0]["cache"]
    for name, c in [(e["name"], e["cache"]) for e in ev] + [("train-alt", alt), ("cal", cal)] + list(rev.items()):
        if c is not None and signature(c) != signature(ref):
            raise SystemExit(f"{name} was extracted with other settings than {'the training cache' if train else ev[0]['name']}: "
                             f"{signature(c)} vs {signature(ref)}")
    result = {"args": vars(args), "layout": ref.info.get("layout"), "cue": ref.info.get("cue"),
              "opt_rule": ref.info.get("opt_rule") or "raw",
              "model": ref.info.get("model"), "revision": ref.info.get("revision")}
    score = lambda Zs: selection_score(ev, Zs)                       # dev + sel; the gate splits are never looked at
    run = lambda m: head_logits(m, ev, use_opts, args.device)

    # ---------------------------------------------------------------- training
    model = None
    if args.mode != "zero":
        drop = set(filter(None, args.drop_soft_sources.split(",")))
        for c in (train, alt):
            for m in (c.meta if c is not None and drop else ()):
                if m.get("soft_source") in drop:
                    m["soft"] = None
        if args.boost_categories and args.boost != 1.0:
            rx, hit = re.compile(args.boost_categories, re.I), 0
            for c in (train, alt):
                for m in (c.meta if c is not None else ()):
                    if rx.search(m.get("category") or ""):
                        m["weight"] = float(m.get("weight") or 1.0) * args.boost; hit += c is train
            mass = sum(float(m.get("weight") or 1.0) for m in train.meta)
            print(f"boost x{args.boost:g}: {hit:,} training questions match; they now carry "
                  f"{100 * sum(float(m.get('weight') or 1.0) for m in train.meta if rx.search(m.get('category') or '')) / mass:.1f}% of the weight", flush=True)
        alt_of = {(m["rid"], m["id"]): i for i, m in enumerate(alt.meta)} if alt is not None else {}
        first = train.get(0)
        if first["final"] is None:
            raise SystemExit(f"{args.train} holds no features (it was extracted with --no-features)")
        hidden = first["final"].shape[-1]
        if args.mode == "fold" and train.taps[-1] != train.info.get("n_layers"):
            raise SystemExit(f"fold corrects the LM head, which reads the top layer: the last final tap must be "
                             f"{train.info.get('n_layers')} (got {train.taps[-1]})")
        torch.manual_seed(args.seed)
        model = OutputBlock(hidden=hidden, n_taps_final=first["final"].shape[0], n_taps_opt=first["opts"].shape[1] if use_opts else 1,
                            d=args.d, n_codes=N_CODES, mode=args.mode, depth=args.depth, dropout=args.dropout,
                            tap_mix=args.tap_mix, code_emb=args.code_emb, residual=not args.no_residual).to(args.device)
        decay = [p for p in model.parameters() if p.ndim > 1]; plain = [p for p in model.parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": plain, "weight_decay": 0.0}], lr=args.lr)
        n_opt = np.array([m["n_opt"] for m in train.meta])
        # --train-share: whole requests, chosen by a hash of the request id (the same subset in every run and seed)
        pool = np.array([i for i, m in enumerate(train.meta)
                         if args.train_share >= 1.0 or text_hash("share|" + m["rid"].split("#")[0]) / 2.0 ** 64 < args.train_share])
        drop_fam = set(filter(None, args.train_drop_families.split(",")))
        if drop_fam:
            pool = np.array([i for i in pool if train.meta[i].get("family") not in drop_fam])
        if not len(pool):
            raise SystemExit("--train-share / --train-drop-families leave no training question")

        def epoch_chunks(epoch: int, of: np.ndarray = pool) -> list[list[int]]:
            """Batches of one epoch: questions bucketed by option count (little padding), batch order shuffled.
            A function of (seed, epoch) only, so a resumed run sees the same batches."""
            rng = np.random.default_rng([args.seed, epoch])
            order = of[rng.permutation(len(of))]
            order = order[np.argsort(n_opt[order], kind="stable")]
            chunks, cur = [], []
            for i in order:
                if cur and (len(cur) >= args.bs or (len(cur) + 1) * n_opt[i] > args.max_cells):
                    chunks.append(cur); cur = []
                cur.append(int(i))
            chunks.append(cur)
            return [chunks[j] for j in rng.permutation(len(chunks))]

        per_epoch = len(epoch_chunks(0))
        full_steps = len(epoch_chunks(0, np.arange(len(train))))     # steps follow the FULL set: a subset is seen more often
        steps = max(1, int(round(args.epochs * full_steps))); warm = max(1, int(args.warmup * steps))
        every = args.eval_every or max(1, steps // 12)
        sched = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps))))
        step, keep, best, history, t0 = 0, [], None, [], time.time()
        settings = {k: getattr(args, k) for k in RESUME_KEYS}
        ckpt = out / "ckpt.pt"
        if ckpt.exists():
            ck = torch.load(ckpt, map_location="cpu", weights_only=True)
            diff = sorted(k for k in settings if ck["settings"].get(k) != settings[k])
            if diff:
                raise SystemExit(f"{ckpt} was written with different settings ({', '.join(diff)}): use a new --out")
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            step, keep, best, history = ck["step"], ck["keep"], ck["best"], ck["history"]
            print(f"resumed at step {step:,}", flush=True)

        def save_ckpt():
            tmp = out / "ckpt.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "keep": keep, "best": best,
                        "history": history, "settings": settings}, tmp)
            os.replace(tmp, ckpt); push(out, args.mirror, ["ckpt.pt"])

        result["trainable_params"] = model.n_trainable(); result["steps"] = steps; result["train_questions"] = int(len(pool))
        print(f"train questions {len(pool):,} of {len(train):,} | {per_epoch:,} batches per epoch | steps {steps:,} | "
              f"trainable {model.n_trainable():,}", flush=True)
        chunks, chunks_epoch = None, -1
        while step < steps:
            epoch, pos = divmod(step, per_epoch)
            if epoch != chunks_epoch:
                chunks, chunks_epoch = epoch_chunks(epoch), epoch
            torch.manual_seed(args.seed * 1_000_003 + step)          # dropout does not depend on where a run was resumed
            z0, final, qtype, mask, opts, hard, soft, weight, metas = collate(train, chunks[pos], use_opts, args.device, args.smoothing)
            model.train()
            for g in opt.param_groups:
                g["lr"] = args.lr * sched(step)
            logits = model(z0, final, qtype, mask, opts)
            loss = output_block_loss(logits, hard, soft, qtype, weight, args.kl_weight, args.ordinal_weight)
            if alt is not None:                                      # the same questions in a second option order
                prng = np.random.default_rng([args.seed, 7, step])
                pick = [(b, alt_of.get((m["rid"], m["id"]))) for b, m in enumerate(metas)
                        if m["qtype"] != "score" and m["n_opt"] > 1
                        and prng.random() < (args.pair_share_2opt if m["n_opt"] == 2 else args.pair_share)]
                pick = [(b, j) for b, j in pick if j is not None and alt.meta[j]["perm"] != metas[b]["perm"]]
                if pick:
                    z2, f2, q2, m2, o2, h2, s2, w2, metas2 = collate(alt, [j for _, j in pick], use_opts, args.device, args.smoothing)
                    logits2 = model(z2, f2, q2, m2, o2)
                    n1, n2 = float(weight.sum()), float(w2.sum())
                    loss = (loss * n1 + output_block_loss(logits2, h2, s2, q2, w2, args.kl_weight, args.ordinal_weight) * n2) / (n1 + n2)
                    loss = loss + args.consistency * consistency_loss(
                        logits[[b for b, _ in pick]], logits2, [metas[b]["perm"] for b, _ in pick], [m["perm"] for m in metas2])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            if step % 100 == 0:
                print(f"step {step:,}/{steps:,} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s", flush=True)
            if step % every == 0 or step == steps:
                sc = score(run(model))
                sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                keep = (keep + [sd])[-args.avg_last:]
                if best is None or tuple(sc) > tuple(best["score"]):
                    best = {"score": list(sc), "step": step, "sd": sd}
                history.append({"step": step, "composite": sc[0], "macro_nll": -sc[1], "train_loss": float(loss.item())})
                print(f"  eval step {step:,}: composite {100 * sc[0]:.2f} | macro NLL {-sc[1]:.4f}", flush=True)
                save_ckpt()
            elif args.ckpt_every and step % args.ckpt_every == 0:
                save_ckpt()
        # the weights that ship: the best single evaluation or the average of the last ones, whichever scores higher
        chosen = {"best_single": {"step": best["step"], "composite": best["score"][0]}, "kept": "best_single"}
        model.load_state_dict(best["sd"])
        if len(keep) > 1:
            avg = {k: sum(sd[k].float() for sd in keep) / len(keep) if keep[0][k].is_floating_point() else keep[-1][k] for k in keep[0]}
            model.load_state_dict(avg)
            sc = score(run(model))
            chosen["average_of_last"] = {"n": len(keep), "composite": sc[0]}
            if tuple(sc) > tuple(best["score"]):
                chosen["kept"] = "average_of_last"
            else:
                model.load_state_dict(best["sd"])
        result["selection"] = chosen; result["history"] = history
        model.eval()

    # shrink + fallback buckets on held-out half 1, temperatures on the calibration split, reports for every split
    result.update(finalize(model, ev, cal, rev, use_opts, args.device, args.seed))
    if model is not None:
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "head": model.config(),
                    "mode": args.mode, "hidden": hidden, "taps": train.taps, "opt_taps": train.opt_taps if use_opts else None,
                    "layout": train.info.get("layout"), "cue": train.info.get("cue"),
                    "opt_rule": train.info.get("opt_rule") or "raw", "n_layers": train.info.get("n_layers"),
                    "model": train.info.get("model"), "revision": train.info.get("revision"), "args": vars(args)},
                   out / "output_block.pt")
    json.dump(result, open(out / "report.json", "w"), indent=1)
    push(out, args.mirror, ["output_block.pt", "report.json"])

    print_summary(result)


if __name__ == "__main__":
    main()
