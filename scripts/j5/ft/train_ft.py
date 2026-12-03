"""Full fine-tuning of an RWKV-7 backbone on the head corpus (docs/J5_2.9B_全量微调实施方案_2026-11-27.md).

    python scripts/j5/ft/train_ft.py --config configs/j5ft/pilot.json --out /content/runs/ft29-pilot

Every weight is trained (fp32 master weights, bf16 autocast, 8-bit AdamW, averaged weights). A request is read as in
serving: preamble once, one fork of the state per answer block, gradients through the fork (`model.fork`; false =
every question as its own full sequence). The answer is the model's own LM-head logits over the option codes.

  step          gradients are accumulated over micro-batches until `batching.step_tokens` tokens have been read
  window        `data.window` requests: the unit of shuffling, of the learning-rate clock, of evaluation and of
                saving. A window always ends on an optimizer step, so a state saved there holds everything, and a
                run resumed from it reads exactly the batches an uninterrupted run would have read.
  evaluation    every `eval.every_minutes` (at a window end) on parts of our own dev and held-out-half-1 files, for
                the raw and the averaged weights; the best so far is exported to snap/best. Never on Decision Index
                rows: those are scored afterwards from the exported snapshots, as a report only.
  snapshots     bf16 model directories at the progress marks of `checkpoint.snapshots_at` (raw weights) and at the
                end (snap/last-raw, snap/last-ema): what eval_ft.py, finalize_ft.py and the DI engine load.
  state         the full resumable state every `checkpoint.full_every_minutes` (j5ft.ckpt).

--stop-after-minutes ends the run at the next window end with a saved state (status "deadline"): start the same
command again to continue. `--tiny-ref-dir` swaps in a tiny random model for the CPU smoke test.

`init_from` (config): the run directory of ANOTHER run. A run that has no state of its own then starts from that
run's saved weights, averaged weights and optimizer moments, with its own data, schedule and averaging horizon
(j5ft.ckpt.load_init): a branch, e.g. the mix test of 2026-11-28 (configs/j5ft/mixtest.json). Its step counter
starts at 0; where it came from is stored in its state (`init_from`) and in every exported manifest.
"""
from __future__ import annotations
import argparse, json, math, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import torch

from j5head.cache import push
from j5head.layout import cue_code_ids
from j5head.loading import frozen_codes, load_backbone, resolve_revision
from j5ft.ckpt import base_snapshot, export_model, load_init, load_state, save_state
from j5ft.data import Plan, _h64, keep_probability, line_offsets, n_windows, prefetch, rows_of, windows
from j5ft.evalft import read_split, selection_score
from j5ft.loss import ft_loss
from j5ft.model import MODEL_29B, REV_29B, TrainableRwkv, prepare_trainable
from macjev.train.ema import EMA

DEFAULTS = {
    "name": "ft29", "seed": 0,
    "init_from": None,           # run directory of another run: a new run starts from its saved state (a branch)
    "deterministic": False,      # torch deterministic algorithms: bit-identical reruns (the CPU smoke test); slower on CUDA
    "model": {"base": MODEL_29B, "revision": REV_29B, "amp": None, "gradient_checkpointing": True, "fork": True, "wkv": "chunked"},
    "render": {"layout": "qfirst", "cue": "paren", "opt_rule": "v3", "max_tokens": 34304},
    "data": {"requests": "data/pool-j5/head-corpus-v3/core.jsonl", "stats": "configs/j5ft/stats_core.json", "epochs": 1.0,
             "window": 2000, "pair_share": 0.25, "pair_share_2opt": 1.0, "solo_share": 0.2, "solo_max_tokens": 0, "solo_max_questions": 0,
             "cap": {"share": 0.15, "sets": ["procedural-choices", "procedural-typed", "jev-distill-v3"],
                     "reduce": ["procedural-choices", "procedural-typed"]},
             "long_boost": 2, "max_unit_tokens": 0, "drop_soft_sources": [], "limit_requests": 0},
    "batching": {"micro_tokens": 8192, "ans_tokens": 8192, "max_seqs": 256, "step_tokens": 131072},
    "optim": {"kind": "adamw8bit", "lr": 1.5e-5, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.01,
              "warmup_frac": 0.03, "min_lr_frac": 0.1, "clip": 1.0},
    "loss": {"kl_weight": 0.7, "label_smoothing": 0.05, "ordinal_weight": 0.2, "consistency_weight": 0.1, "vocab_weight": 0.1,
             "vocab_target": "plain"},     # mixed = the full-vocabulary term gets the restricted term's target (v4 runs)
    "ema": {"decay": 0.999, "device": "model"},
    "eval": {"every_minutes": 60.0, "at_start": False, "dir": "data/pool-j5/head-corpus-v3",
             "dev": {"file": "dev_seen.jsonl", "every": 12}, "sel": {"file": "heldout_sel.jsonl", "every": 4},
             "max_pre_tokens": 40000, "max_ans_tokens": 16000, "max_seqs": 256},
    "checkpoint": {"full_every_minutes": 30.0, "snapshots_at": [], "final_state": True, "free_reserve_gb": 15.0},
    "max_bad_steps": 3,
}
# a run can only be resumed with these unchanged: they decide the batches, the weights or the schedule
RESUME_KEYS = ("seed", "model", "revision", "plan", "step_tokens", "optim", "loss", "ema", "drop_soft_sources")


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if k.startswith("_"):
            continue
        if k not in base:
            raise SystemExit(f"unknown config key: {k}")
        out[k] = merge(base[k], v) if isinstance(base[k], dict) and isinstance(v, dict) and k not in ("cap",) else v
    return out


def lr_factor(p: float, warmup: float, min_frac: float) -> float:
    """Linear warm-up over the first `warmup` of the run, then cosine down to `min_frac`."""
    p = min(1.0, max(0.0, p))
    return min(1.0, (p + 1e-9) / max(warmup, 1e-9)) * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * p)))


def build_optimizer(model, o: dict, device):
    """Weight decay on weight matrices only (as RWKV-LM does): not on the per-channel mixing vectors, the low-rank
    factors or the norms."""
    decay, plain = [], []
    for n, p in model.named_parameters():
        (decay if n.endswith(".weight") and p.squeeze().ndim >= 2 else plain).append(p)
    groups = [{"params": decay, "weight_decay": o["weight_decay"]}, {"params": plain, "weight_decay": 0.0}]
    kw = {"lr": o["lr"], "betas": tuple(o["betas"]), "eps": o["eps"]}
    if o["kind"] == "adamw8bit":
        if device.type != "cuda":
            raise SystemExit("optim.kind = adamw8bit needs CUDA (use adamw on CPU)")
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, **kw)
    if o["kind"] != "adamw":
        raise SystemExit("optim.kind: adamw8bit | adamw")
    return torch.optim.AdamW(groups, fused=device.type == "cuda", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", default=None, help="durable copy of the small files (logs, reports); the state is synced separately")
    ap.add_argument("--stop-after-minutes", type=float, default=0.0, help="end at the next window end after this long, with a saved state")
    ap.add_argument("--max-windows", type=int, default=0, help="end after this many windows of this session (smoke runs)")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None)
    args = ap.parse_args()
    cfg = merge(DEFAULTS, json.load(open(args.config, encoding="utf-8")))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    if cfg["deterministic"]:                                # e.g. the embedding's gradient is summed in a fixed order
        torch.use_deterministic_algorithms(True, warn_only=True)
    t_session = time.time()

    # ---------------------------------------------------------------- model
    mc, rc = cfg["model"], cfg["render"]
    revision = "tiny-random" if args.tiny_ref_dir else resolve_revision(mc["base"], mc["revision"])
    model, enc = load_backbone(mc["base"], None if args.tiny_ref_dir else revision, args.device, args.tiny_ref_dir)
    prepare_trainable(model, mc["wkv"])
    dev = next(model.parameters()).device
    codes, _ = frozen_codes(enc)                            # aborts unless the tokenizer reproduces the frozen code table
    tm = TrainableRwkv(model, cue_code_ids(enc, codes, rc["cue"]), amp=mc["amp"], checkpointing=mc["gradient_checkpointing"])
    n_params = sum(p.numel() for p in model.parameters())

    # ---------------------------------------------------------------- data plan
    dc, bc = cfg["data"], cfg["batching"]
    offsets = line_offsets(dc["requests"])
    keep = {}
    if dc["cap"] and dc["cap"].get("reduce"):
        stats = json.load(open(dc["stats"], encoding="utf-8"))
        if stats["requests"] != len(offsets) or stats["bytes"] != os.path.getsize(dc["requests"]):
            raise SystemExit(f"{dc['stats']} does not describe {dc['requests']}: run scripts/j5/ft/corpus_stats.py again")
        x = keep_probability(stats, dc["cap"]["sets"], dc["cap"]["reduce"], dc["cap"]["share"], dc["long_boost"])
        keep = {s: round(x, 6) for s in dc["cap"]["reduce"]}
    plan = Plan(requests=dc["requests"], layout=rc["layout"], cue=rc["cue"], opt_rule=rc["opt_rule"], max_tokens=rc["max_tokens"],
                epochs=dc["epochs"], window=dc["window"], seed=cfg["seed"], pair_share=dc["pair_share"],
                pair_share_2opt=dc["pair_share_2opt"], solo_share=dc["solo_share"], solo_max_tokens=dc["solo_max_tokens"],
                solo_max_questions=dc["solo_max_questions"], keep=keep, long_boost=dc["long_boost"],
                max_unit_tokens=dc["max_unit_tokens"], micro_tokens=bc["micro_tokens"], ans_tokens=bc["ans_tokens"],
                max_seqs=bc["max_seqs"], limit_requests=dc["limit_requests"])
    per_pass = n_windows(plan, len(offsets)); total_windows = max(1, sum(per_pass))
    drop = set(dc["drop_soft_sources"])

    # ---------------------------------------------------------------- optimizer, averaged weights, state
    opt = build_optimizer(model, cfg["optim"], dev)
    ema = EMA(model, cfg["ema"]["decay"], True, device=cfg["ema"]["device"]) if cfg["ema"]["decay"] else None
    # a key added after the first runs is stored only when it differs from what those runs did: their states stay resumable
    loss_set = {k: v for k, v in cfg["loss"].items() if (k, v) != ("vocab_target", "plain")}
    settings = {"seed": cfg["seed"], "model": mc, "revision": revision, "plan": plan.as_dict(), "step_tokens": bc["step_tokens"],
                "optim": cfg["optim"], "loss": loss_set, "ema": cfg["ema"], "drop_soft_sources": sorted(drop),
                "name": cfg["name"], "config": args.config, "init_from": cfg["init_from"]}
    st = load_state(out, model, ema, opt, settings, RESUME_KEYS)
    origin = None
    if st is None and cfg["init_from"]:
        origin = load_init(cfg["init_from"], model, ema, opt, {"model": mc, "revision": revision})
        print(f"branch: weights, averaged weights and optimizer of {origin['run']} (its step {origin['steps']}, "
              f"{origin['tokens']:,} tokens, saved {origin['saved']})", flush=True)
    if st is None:
        st = {"epoch": 0, "window": 0, "windows_done": 0, "steps": 0, "requests": 0, "questions": 0, "tokens": 0,
              "seconds": 0.0, "bad_steps": 0, "bad_run": 0, "skipped_oom": 0, "oom_events": 0, "nonfinite_batches": 0,
              "capped_requests": 0, "long_copies": 0, "over_limit_units": 0, "over_budget_units": 0,
              "questions_with_more_options_than_codes": 0, "best": None, "snapshots": [], "evals": [], "status": "training"}
        if origin:
            st["init_from"] = origin
    else:
        print(f"resumed at pass {st['epoch']} window {st['window']} (step {st['steps']}, {st['tokens']:,} tokens)", flush=True)

    # a report left by an earlier session that ended at its deadline: the checkpoint sync and the supervisor read the
    # report of THIS session to know that it is over. A stop request left behind must not end this session either.
    for stale in ("report.json", "STOP", "HOLDING"):
        (out / stale).unlink(missing_ok=True)
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    skipped_log = open(out / "skipped.jsonl", "a", encoding="utf-8")
    json.dump({**settings, "params": n_params, "windows_per_pass": per_pass, "keep": keep, "device": str(dev),
               "amp": tm.amp, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None},
              open(out / "setup.json", "w"), indent=1)
    print(f"{cfg['name']}: {n_params:,} parameters | passes {plan.epochs} | windows {per_pass} x {plan.window} requests | "
          f"keep {keep or 'all'} | long x{plan.long_boost} | amp {tm.amp} | checkpointing {tm.checkpointing} | fork {mc['fork']} | wkv {mc['wkv']}", flush=True)

    # ---------------------------------------------------------------- evaluation and exports
    ec, cc = cfg["eval"], cfg["checkpoint"]
    base_dir = None if args.tiny_ref_dir else base_snapshot(mc["base"], revision)
    snap_dtype = torch.float32 if args.tiny_ref_dir else torch.bfloat16      # the tiny export stays exact

    def progress() -> float:
        return st["windows_done"] / total_windows

    def export(tag: str, which: str, extra: dict | None = None) -> bool:
        """bf16 model directory snap/<tag> from the raw or the averaged weights. Skipped (loudly) when the disk
        would fall under the reserve."""
        need = 2 * n_params * (4 if args.tiny_ref_dir else 2)
        free = shutil.disk_usage(out).free
        if free - need < cc["free_reserve_gb"] * 2 ** 30:
            print(f"  SNAPSHOT SKIPPED {tag}: {free / 2 ** 30:.1f} GB free, needs {need / 2 ** 30:.1f} GB + reserve", flush=True)
            return False
        t0 = time.time()
        tensors = dict(model.state_dict())
        if which == "ema":
            tensors.update(ema.named_tensors())
        man = export_model(tensors, out / "snap" / tag, base_dir, {
            "base": mc["base"], "base_revision": revision, "run": cfg["name"], "which": which, "steps": st["steps"],
            "tokens": st["tokens"], "progress": round(progress(), 4), "layout": rc["layout"], "cue": rc["cue"],
            "opt_rule": rc["opt_rule"], **({"init_from": st["init_from"]} if st.get("init_from") else {}), **(extra or {})}, snap_dtype)
        print(f"  snapshot {tag} ({which}) {man['weights_bytes'] / 2 ** 30:.2f} GB in {time.time() - t0:.0f}s", flush=True)
        return True

    def read_eval(name: str) -> dict:
        e = ec[name]
        return read_split(tm, enc, codes, str(Path(ec["dir"]) / e["file"]), every=e["every"], solo_share=1.0,
                          layout=rc["layout"], cue=rc["cue"], opt_rule=rc["opt_rule"], max_tokens=rc["max_tokens"],
                          max_pre_tokens=ec["max_pre_tokens"], max_ans_tokens=ec["max_ans_tokens"], max_seqs=ec["max_seqs"])

    def evaluate(tag: str) -> dict:
        """Selection score of the raw and of the averaged weights; the best so far is exported to snap/best."""
        t0 = time.time(); model.eval(); rec = {"at": tag, "steps": st["steps"], "tokens": st["tokens"], "progress": round(progress(), 4)}
        variants = ["raw"] + (["ema"] if ema is not None and ema.updates > 0 else [])
        for which in variants:
            backup = ema.swap_into(model) if which == "ema" else None
            try:
                sc = selection_score(read_eval("dev"), read_eval("sel"))
                rec[which] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in sc.items()}
                print(f"  eval {tag} [{which}] score {100 * sc['score']:.2f} (all held-out {100 * sc['score_all']:.2f}) | dev acc "
                      f"{sc['dev_acc']:.4f} | held-out acc {sc['sel_acc']:.4f} | dev NLL {sc['dev_nll']:.4f}", flush=True)
                key = [sc["score"], sc["neg_nll"]]
                if st["steps"] > 0 and (st["best"] is None or key > st["best"]["key"]):
                    if export("best", which, {"selection": rec[which], "at": tag}):
                        st["best"] = {"key": key, "which": which, "at": tag, "steps": st["steps"]}
            finally:
                if backup is not None:
                    ema.restore(model, backup)
        model.train()
        rec["seconds"] = round(time.time() - t0, 1)
        st["evals"].append(rec)
        return rec

    def save_full():
        secs = save_state(out, model, ema, opt, st, settings)
        push(out, args.mirror, ["train_log.jsonl", "skipped.jsonl", "setup.json"])
        print(f"  state saved in {secs:.0f}s (step {st['steps']})", flush=True)

    # ---------------------------------------------------------------- one micro-batch: forward, loss, backward
    lc = cfg["loss"]
    acc = {"tok": 0, "w": 0.0, "q": 0}
    run = {"loss": 0.0, "w": 0.0, "parts": {}, "n": 0}

    def reset_step():
        opt.zero_grad(set_to_none=True); acc.update(tok=0, w=0.0, q=0)

    def micro(batch) -> None:
        """Adds one micro-batch's gradients. On out-of-memory the batch is halved and read again; a single request
        that still does not fit is logged and skipped. If the memory ran out DURING the backward pass, the gradients
        gathered for this step so far are dropped as well: a failed backward leaves them half-written."""
        in_backward = oom = False
        codes_ = logz = loss = None
        try:
            codes_, logz, owner, qidx = tm.forward_batch([it[1] for it in batch], bc["ans_tokens"], bc["max_seqs"], mc["fork"])
            metas, pairs = rows_of(batch, owner, qidx, drop)
            loss, wsum, parts = ft_loss(codes_, logz, metas, pairs, lc["kl_weight"], lc["label_smoothing"], lc["ordinal_weight"],
                                        lc["consistency_weight"], lc["vocab_weight"], lc["vocab_target"])
            if not math.isfinite(float(loss.detach())):
                st["nonfinite_batches"] += 1
                return
            in_backward = True
            (loss * wsum).backward()                        # summed here, divided by the accumulated weight at the step
        except torch.cuda.OutOfMemoryError:
            oom = True                                      # handled BELOW, outside the except block: inside it the
        if oom:                                             # traceback still holds the failed pass's tensors
            st["oom_events"] += 1
            codes_ = logz = loss = None
            if in_backward:
                reset_step()
            torch.cuda.empty_cache()
            if len(batch) == 1:
                unit, rr, _ = batch[0]
                skipped_log.write(json.dumps({"rid": unit["rid"], "epoch": st["epoch"], "window": st["window"],
                                              "preamble_tokens": len(rr.preamble), "longest_tokens": rr.longest,
                                              "answer_blocks": len(rr.answers)}) + "\n"); skipped_log.flush()
                st["skipped_oom"] += 1
                return
            h = len(batch) // 2
            micro(batch[:h]); micro(batch[h:])
            return
        n_tok = sum(it[1].n_tokens_forked for it in batch) if mc["fork"] else \
            sum(len(it[1].preamble) * len(it[1].answers) + sum(len(a.ids) for a in it[1].answers) for it in batch)
        acc["tok"] += n_tok; acc["w"] += wsum; acc["q"] += len(metas)
        st["tokens"] += n_tok; st["questions"] += len(metas)
        run["loss"] += float(loss.detach()) * wsum; run["w"] += wsum; run["n"] += 1
        for k, v in parts.items():
            if v == v:
                run["parts"][k] = run["parts"].get(k, 0.0) + v

    def step_now(p: float) -> float | None:
        """One optimizer step at run progress p. Returns the gradient norm, or None when the step was refused."""
        if acc["w"] <= 0:
            reset_step()
            return None
        for q in model.parameters():
            if q.grad is not None:
                q.grad.div_(acc["w"])
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optim"]["clip"]))
        if not math.isfinite(gnorm):
            st["bad_steps"] += 1; st["bad_run"] += 1
            reset_step()
            if st["bad_run"] >= cfg["max_bad_steps"]:
                raise SystemExit(f"NONFINITE: {st['bad_run']} optimizer steps in a row had a non-finite gradient "
                                 f"(step {st['steps']}); the last saved state is untouched")
            return None
        lr = cfg["optim"]["lr"] * lr_factor(p, cfg["optim"]["warmup_frac"], cfg["optim"]["min_lr_frac"])
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step(); reset_step()
        if ema is not None:
            ema.update(model)
        st["steps"] += 1; st["bad_run"] = 0
        return gnorm

    # ---------------------------------------------------------------- the run
    if ec["at_start"] and st["steps"] == 0 and not st["evals"]:
        evaluate("start")
    last_eval = last_full = time.time()
    marks = sorted(float(x) for x in cc["snapshots_at"])
    session_windows, status = 0, "done"
    model.train(); reset_step()
    for epoch, w, n_win, bs, counts in prefetch(windows(plan, offsets, enc, codes, st["epoch"], st["window"])):
        t_win, tok0, gnorm = time.time(), st["tokens"], None
        torch.manual_seed(_h64("window", str(cfg["seed"]), str(epoch), str(w)) % (2 ** 62))
        run.update(loss=0.0, w=0.0, parts={}, n=0)
        for bi, batch in enumerate(bs):
            micro(batch)
            if acc["tok"] >= bc["step_tokens"]:
                gnorm = step_now((st["windows_done"] + (bi + 1) / len(bs)) / total_windows) or gnorm
        if acc["tok"] or acc["w"]:                          # a window always ends on a step: a state holds everything
            gnorm = step_now((st["windows_done"] + 1) / total_windows) or gnorm
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t_win
        before = progress()
        st["windows_done"] += 1; st["requests"] += counts["requests"]; st["seconds"] += dt
        for k in ("capped_requests", "long_copies", "over_limit_units", "over_budget_units", "questions_with_more_options_than_codes"):
            st[k] += counts[k]
        st["epoch"], st["window"] = (epoch, w + 1) if w + 1 < n_win else (epoch + 1, 0)
        last = st["windows_done"] >= total_windows
        rec = {"epoch": epoch, "window": w, "of": n_win, "progress": round(progress(), 4), "steps": st["steps"],
               "requests": st["requests"], "questions": st["questions"], "tokens": st["tokens"],
               "tokens_per_second": round((st["tokens"] - tok0) / max(dt, 1e-9)),
               "lr": cfg["optim"]["lr"] * lr_factor(progress(), cfg["optim"]["warmup_frac"], cfg["optim"]["min_lr_frac"]),
               "loss": round(run["loss"] / max(run["w"], 1e-9), 5), "grad_norm": None if gnorm is None else round(gnorm, 3),
               "parts": {k: round(v / max(run["n"], 1), 5) for k, v in run["parts"].items()},
               "micro_batches": run["n"], "skipped_oom": st["skipped_oom"], "oom_events": st["oom_events"],
               "bad_steps": st["bad_steps"], "nonfinite_batches": st["nonfinite_batches"],
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if dev.type == "cuda" else None}
        for m in marks:                                     # progress marks crossed by this window: raw-weight snapshots
            if before < m <= progress() + 1e-9:
                tag = f"p{int(round(100 * m)):03d}"
                if export(tag, "raw") and tag not in st["snapshots"]:
                    st["snapshots"].append(tag)
        now = time.time()
        if ec["every_minutes"] and (now - last_eval >= 60 * ec["every_minutes"] or last):
            rec["eval"] = evaluate(f"e{epoch}w{w}"); last_eval = time.time()
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        json.dump({"status": "training", "step": st["steps"], "total_steps": None, "tokens": st["tokens"],
                   "tokens_per_s": rec["tokens_per_second"], "epoch_progress": rec["progress"], "loss": rec["loss"],
                   "updated": time.strftime("%F %T")}, open(out / "progress.json", "w"))       # scripts/colab/jobs.py status()
        session_windows += 1
        stop = (args.stop_after_minutes and time.time() - t_session >= 60 * args.stop_after_minutes) or \
               (args.max_windows and session_windows >= args.max_windows)
        if (out / "STOP").exists():                         # a stop request (budget guard, pause): end here with a saved state
            print("  stop requested (STOP file)", flush=True)
            stop = True
        if last:
            break
        if stop:
            status = "deadline"
        if stop or (cc["full_every_minutes"] is not None and time.time() - last_full >= 60 * cc["full_every_minutes"]):
            st["status"] = "training" if not stop else "deadline"
            save_full(); last_full = time.time()
        if stop:
            break
        # The snapshot scorer (scripts/colab/ft_disnap.sh) asks for the card with a HOLD file: the trainer's cached
        # memory fills the GPU (79 of 80 GB at a 64 GB peak, 2026-11-27), a second process cannot even load a model.
        # At a window end the cache is handed back and training waits until the file is gone (at most an hour).
        if (out / "HOLD").exists():
            t_hold = time.time()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            (out / "HOLDING").write_text(time.strftime("%F %T"))
            print("  holding: the card is lent to the snapshot scorer", flush=True)
            while (out / "HOLD").exists() and time.time() - t_hold < 3600:
                time.sleep(2)
            (out / "HOLDING").unlink(missing_ok=True)
            print(f"  training goes on after {time.time() - t_hold:.0f}s", flush=True)

    # ---------------------------------------------------------------- the end of the run
    if status == "done":
        st["status"] = "done"
        export("last-raw", "raw")
        if ema is not None and ema.updates > 0:
            export("last-ema", "ema")
        if cc["final_state"]:
            save_full()
    summary = {"name": cfg["name"], "status": status, "steps": st["steps"], "tokens": st["tokens"], "requests": st["requests"],
               "questions": st["questions"], "train_seconds": round(st["seconds"], 1),
               "tokens_per_hour": round(3600 * st["tokens"] / max(st["seconds"], 1e-9)), "best": st["best"],
               "snapshots": sorted(p.name for p in (out / "snap").iterdir()) if (out / "snap").exists() else [],
               "evals": st["evals"], "params": n_params, "revision": revision, "keep": keep,
               "counters": {k: st[k] for k in ("skipped_oom", "oom_events", "bad_steps", "nonfinite_batches", "capped_requests",
                                               "long_copies", "over_limit_units", "over_budget_units",
                                               "questions_with_more_options_than_codes")},
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if dev.type == "cuda" else None}
    json.dump({"status": status, "step": st["steps"], "total_steps": None, "tokens": st["tokens"], "tokens_per_s": None,
               "epoch_progress": round(progress(), 4), "updated": time.strftime("%F %T")}, open(out / "progress.json", "w"))
    tmp_report = out / "report.json.tmp"                     # complete or absent: other processes wait for this file
    json.dump(summary, open(tmp_report, "w"), indent=1)
    os.replace(tmp_report, out / "report.json")
    push(out, args.mirror, ["report.json", "train_log.jsonl", "skipped.jsonl", "setup.json"])
    print(f"finished: {status} | step {st['steps']} | {st['tokens']:,} tokens | {summary['tokens_per_hour']:,} tokens/hour", flush=True)


if __name__ == "__main__":
    main()
