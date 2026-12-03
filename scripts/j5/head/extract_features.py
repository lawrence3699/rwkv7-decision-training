"""Run the FROZEN backbone over a request file once: zero-training readout + feature cache for the output block.

On Colab (GPU):
    python scripts/j5/head/extract_features.py --model RWKV/RWKV7-G1l-7.2B-20261031 --revision <commit> \
        --requests data/pool-j5/head-corpus-v2/mini.jsonl --out /content/cache/mini-qfirst \
        --mirror /content/drive/MyDrive/j5/cache/mini-qfirst \
        --layout qfirst --cue paren --taps 8,16,20,24,28,32 --opt-taps 24,32 --solo-share 0.5

Per question it stores the stock option-code logits (the zero-training baseline), the tapped hidden states at the
final position and at each option end, and the marker mass. Nothing is trained here.

  --no-features     zero-training readout only (the S0 arms: layouts x cues x orders)
  --solo-share      share of multi-question requests rendered one question per request (how the Decision Index
                    sends most of its rows); 1.0 for dev / held-out / calibration files
  --perm            stored = the corpus's option order; reverse = its mirror (order-agreement run)
  --every K         every K-th request of the file. The split files are NOT shuffled (s0_probe is grouped by the
                    split its rows came from), so a subsample must be taken with --every, never with --limit
  --mirror          a directory that outlives the VM: finished shards are copied there and pulled back on resume

Resumable: finished shards are skipped, and a run can only be resumed with the settings it was started with.
`--tiny-ref-dir` swaps in a tiny random model for a CPU smoke test.
"""
from __future__ import annotations
import argparse, collections, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import torch
from j5head.backbone import FrozenBackbone
from j5head.cache import ShardWriter, push
from j5head.layout import (CTX_LIMIT, CUES, DEFAULT_CUE, DEFAULT_OPTION_RULE, LAYOUTS, OPTION_RULES, Question, anchor_last,
                           cue_code_ids, render_request, text_hash, shown_options)
from j5head.loading import DEFAULT_MODEL, frozen_codes, load_backbone, resolve_revision, scale_taps

TOKENIZER_TOLERANCE = 0.01            # mean relative difference of material token counts vs the corpus's own counts
META_KEYS = ("id", "set", "family", "category", "upstream", "lang", "qtype", "gold", "soft", "soft_source", "weight",
             "opt_kind", "opt_conflict")


def load_model(args):
    """(model, encode, revision actually loaded). The real model is always pinned to one commit of its repo."""
    if args.tiny_ref_dir:
        return (*load_backbone(args.model, None, args.device, args.tiny_ref_dir), "tiny-random")
    rev = resolve_revision(args.model, args.revision)
    return (*load_backbone(args.model, rev, args.device), rev)


def is_solo(rid: str, share: float) -> bool:
    """Whether this request is rendered one question per request. A hash of the request id: the same in every run."""
    return share >= 1.0 or (share > 0.0 and text_hash("solo|" + rid) / 2.0 ** 64 < share)


def split_request(req: dict, solo: bool) -> list[tuple[str, list[dict]]]:
    """(request id, questions) units to render: the request as it is, or one unit per question (`rid#i`)."""
    qs = req["questions"]
    if solo and len(qs) > 1:
        return [(f"{req['rid']}#{i}", [q]) for i, q in enumerate(qs)]
    return [(req["rid"], qs)]


def batches(reqs, max_pre_tokens: int, max_ans_tokens: int, max_seqs: int = 0):
    """Items sorted by preamble length (item[1] is the RenderedRequest); a batch is closed when its padded preambles
    would pass `max_pre_tokens`, when it would hold more than `max_seqs` requests, or when its answer blocks
    together would pass max(max_pre_tokens, max_ans_tokens) tokens.
    The answer blocks are grouped again by length inside `FrozenBackbone.read` (each group at most `max_ans_tokens`
    padded tokens), so one long answer block no longer closes the batch: until 2026-11-26 the rule here was
    (longest answer x number of answers > max_ans_tokens), which cut batches to a median of 14 requests on the S0
    probe set and left the preamble passes mostly empty."""
    cur, pre_max, n_ans = [], 0, 0
    ans_cap = max(max_pre_tokens or 0, max_ans_tokens or 0)
    for r in sorted(reqs, key=lambda x: len(x[1].preamble)):
        rr = r[1]
        p = max(pre_max, len(rr.preamble)); n = n_ans + sum(len(x.ids) for x in rr.answers)
        if cur and (p * (len(cur) + 1) > max_pre_tokens or (ans_cap and n > ans_cap) or (max_seqs and len(cur) >= max_seqs)):
            yield cur
            cur, p, n = [], len(rr.preamble), sum(len(x.ids) for x in rr.answers)
        cur.append(r); pre_max, n_ans = p, n
    if cur:
        yield cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="commit hash of the model repo, or 'latest' to pin the current one")
    ap.add_argument("--requests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", default=None, help="durable copy of the cache (mounted Drive / bucket)")
    ap.add_argument("--layout", default="qfirst", choices=LAYOUTS); ap.add_argument("--cue", default=DEFAULT_CUE, choices=list(CUES))
    ap.add_argument("--opt-rule", default=DEFAULT_OPTION_RULE, choices=OPTION_RULES,
                    help="which part of an option text is displayed (layout.shown_options); raw = as it arrives")
    ap.add_argument("--taps", default="8,16,20,24,28,32"); ap.add_argument("--opt-taps", default="24,32")
    ap.add_argument("--no-features", action="store_true", help="zero-training readout only (S0)")
    ap.add_argument("--perm", default="stored", choices=["stored", "identity", "reverse"],
                    help="option order: stored = the corpus permutation; reverse = its mirror (order-agreement run)")
    ap.add_argument("--solo-share", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=CTX_LIMIT, help="trained context: longer renderings fall back to a shorter layout")
    ap.add_argument("--skip-over-limit", action="store_true", help="drop units that exceed --max-tokens in every layout (training caches)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--every", type=int, default=1,
                    help="use every K-th request of the file: an even subsample of a file that is not shuffled (--limit takes the head)")
    # padded tokens / sequences per backbone pass; unmeasured on the 7.2B model: raise them while the peak memory printed below allows
    ap.add_argument("--max-pre-tokens", type=int, default=64000); ap.add_argument("--max-ans-tokens", type=int, default=16000)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--shard", type=int, default=20000); ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny-ref-dir", default=None)
    ap.add_argument("--alt-out", default=None,
                    help="second cache of the SAME questions with the option order mirrored, written from the same "
                         "preamble pass (the material is read once; only the answer blocks are read twice). "
                         "Replaces a separate run with --perm reverse at about a third of its cost.")
    ap.add_argument("--only-changed-vs", default=None, choices=OPTION_RULES,
                    help="keep only the questions whose displayed options differ between --opt-rule and this rule "
                         "(a paired comparison of two option rules needs nothing else; use with --solo-share 1.0)")
    args = ap.parse_args()

    model, enc, revision = load_model(args)
    n_layers = model.config.num_hidden_layers
    taps = [int(x) for x in args.taps.split(",")]; opt_taps = [int(x) for x in args.opt_taps.split(",")]
    if args.tiny_ref_dir:                                # map the 7.2B tap indices onto the tiny model
        taps, opt_taps = scale_taps(taps, n_layers), scale_taps(opt_taps, n_layers)
    all_taps = sorted(set(taps) | set(opt_taps))
    codes, _ = frozen_codes(enc)                         # aborts unless the tokenizer reproduces the frozen code table
    bb = FrozenBackbone(model, taps=all_taps, code_token_ids=cue_code_ids(enc, codes, args.cue))
    fi, oi = [all_taps.index(t) for t in taps], [all_taps.index(t) for t in opt_taps]
    want = ("code_logits",) if args.no_features else ("code_logits", "final", "opts")

    w = ShardWriter(args.out, n_codes=len(codes), shard_size=args.shard, mirror=args.mirror)
    skip = w.done_questions
    w2 = skip2 = None
    if args.alt_out:
        if args.perm != "stored":
            raise SystemExit("--alt-out mirrors the stored order: use it with --perm stored")
        w2 = ShardWriter(args.alt_out, n_codes=len(codes), shard_size=args.shard,
                         mirror=(str(Path(args.mirror).with_name(Path(args.mirror).name + "-rev")) if args.mirror else None))
        skip2 = w2.done_questions
    info = {"model": args.model, "revision": revision, "layout": args.layout, "cue": args.cue, "opt_rule": args.opt_rule,
            "perm": args.perm,
            "taps": taps, "opt_taps": opt_taps, "n_layers": n_layers, "hidden": model.config.hidden_size,
            "requests": args.requests, "solo_share": args.solo_share, "max_tokens": args.max_tokens,
            "skip_over_limit": args.skip_over_limit, "limit": args.limit, "every": args.every, "chunk": args.chunk,
            "max_pre_tokens": args.max_pre_tokens, "max_ans_tokens": args.max_ans_tokens, "max_seqs": args.max_seqs,
            "shard": args.shard, "features": not args.no_features}
    # resuming is only valid with the settings of the first run: the batch order depends on them
    setup = Path(args.out) / "setup.json"
    if setup.exists():
        old = json.load(open(setup))
        diff = sorted(k for k in info if old.get(k) != info[k])
        if diff:
            raise SystemExit(f"{args.out} was started with different settings ({', '.join(diff)}): use a new --out")
    else:
        json.dump(info, open(setup, "w"), indent=1)
        push(args.out, args.mirror, ["setup.json"])
    info2 = dict(info, perm="reverse", shared_preamble_with=str(args.out)) if w2 else None
    if w2:
        setup2 = Path(args.alt_out) / "setup.json"
        if setup2.exists():
            old2 = json.load(open(setup2)); diff = sorted(k for k in info2 if old2.get(k) != info2[k])
            if diff:
                raise SystemExit(f"{args.alt_out} was started with different settings ({', '.join(diff)}): use a new --alt-out")
        else:
            json.dump(info2, open(setup2, "w"), indent=1)
    if skip:
        print(f"resuming after {skip:,} finished questions", flush=True)
    cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    seen = tok_total = 0; t0 = time.time(); tok_diff = []; line_no = -1
    alt_tok_total_box = [0]                              # answer-block tokens of the mirrored order (rendered, incl. skipped batches)
    used = collections.Counter(); dropped = collections.Counter()
    with open(args.requests, encoding="utf-8") as f:
        while True:
            chunk, n_chunk_q = [], 0
            for line in f:
                line_no += 1
                if line_no % args.every:
                    continue
                req = json.loads(line)
                if len(tok_diff) < 200:                  # tokenizer sanity: material token count vs the corpus's own count
                    tok_diff.append(abs(len(enc(req["state"])) - req["n_tok_state"]) / max(1, req["n_tok_state"]))
                for rid, qd in split_request(req, is_solo(req["rid"], args.solo_share)):
                    keep = [q for q in qd if len(q["options"]) <= len(codes)]
                    dropped["questions_with_more_options_than_codes"] += len(qd) - len(keep)
                    if args.only_changed_vs:
                        same = [q for q in keep if shown_options(q["options"], q["qtype"] == "score", args.opt_rule)
                                == shown_options(q["options"], q["qtype"] == "score", args.only_changed_vs)]
                        dropped["questions_shown_the_same_under_both_rules"] += len(same)
                        keep = [q for q in keep if q not in same]
                    if not keep:
                        continue
                    qs = []
                    for q in keep:
                        if q["qtype"] == "score" or args.perm == "identity":
                            perm = list(range(len(q["options"])))
                        else:
                            perm = anchor_last(q["options"], q["perm"] if args.perm == "stored" else q["perm"][::-1])
                        qs.append(Question(q["ins"], q["options"], perm, ordered=q["qtype"] == "score"))
                    rr = render_request(req["state"], qs, codes, enc, args.layout, args.cue, args.max_tokens or None, args.opt_rule)
                    if rr.over_limit and args.skip_over_limit:
                        dropped["units_over_the_token_limit"] += 1; dropped["questions_over_the_token_limit"] += len(keep)
                        continue
                    used[rr.layout] += 1; used["over_limit"] += int(rr.over_limit)
                    n_own = len(rr.answers)
                    if w2 is not None:                   # the mirrored order, in the layout the stored order ended up with
                        qs2 = [Question(x.ins, x.options, x.perm if x.ordered else anchor_last(x.options, q["perm"][::-1]),
                                        ordered=x.ordered) for x, q in zip(qs, keep)]
                        r2 = render_request(req["state"], qs2, codes, enc, rr.layout, args.cue, None, args.opt_rule)
                        if r2.preamble != rr.preamble or r2.layout != rr.layout:
                            raise SystemExit(f"--alt-out: the preamble of {rid} depends on the option order in layout "
                                             f"{rr.layout}; use a layout that keeps the options out of the preamble")
                        alt_tok_total_box[0] += sum(len(a.ids) for a in r2.answers)
                        rr = type(rr)(preamble=rr.preamble, answers=rr.answers + r2.answers, layout=rr.layout, over_limit=rr.over_limit)
                    chunk.append(({"rid": rid, "questions": keep, "n_own": n_own}, rr)); n_chunk_q += len(keep)
                if len(chunk) >= args.chunk or (args.limit and seen + n_chunk_q >= args.limit):
                    break
            if not chunk:
                break
            if tok_diff and seen == 0:
                rel = sum(tok_diff) / len(tok_diff)
                if rel > TOKENIZER_TOLERANCE:
                    raise SystemExit(f"tokenizer disagreement: material token counts differ from the corpus's by {rel:.1%} on "
                                     f"average over {len(tok_diff)} requests (limit {TOKENIZER_TOLERANCE:.0%}). The corpus was "
                                     "counted with scripts/j5/rwkv_tok.py; check the tokenizer revision before reading anything.")
            for batch in batches(chunk, args.max_pre_tokens, args.max_ans_tokens, args.max_seqs):
                nq = sum(len(r[0]["questions"]) for r in batch)
                if seen + nq <= (skip if w2 is None else min(skip, skip2)):   # already in a finished shard (of both caches)
                    seen += nq; continue
                # halves the batch when memory runs out; a single request that cannot be read raises (nothing may go missing)
                feats, _ = bb.read_safe([r[1] for r in batch], want=want, max_ans_tokens=args.max_ans_tokens, max_seqs=args.max_seqs)
                tok_total += sum(r[1].n_tokens_forked for r in batch)
                j1 = j2 = 0                                # running question number inside the batch, per cache
                for ft in feats:
                    unit, rr = batch[ft.req]; n_own = unit["n_own"]
                    alt = ft.q >= n_own                  # the second half of a request's answer blocks is the mirrored order
                    if alt:
                        qi, j2, dst, done = ft.q - n_own, j2 + 1, w2, skip2
                        if seen + j2 - 1 < done:
                            continue
                    else:
                        qi, j1, dst, done = ft.q, j1 + 1, w, skip
                        if seen + j1 - 1 < done:         # head of the batch that straddles the last finished shard
                            continue
                    q = unit["questions"][qi]; a = rr.answers[ft.q]
                    meta = {k: q.get(k) for k in META_KEYS}
                    meta.update(rid=unit["rid"], n_opt=ft.n_opt, perm=a.perm, marker_mass=ft.marker_mass,
                                n_tok=len(rr.preamble) + len(a.ids), n_q=n_own, solo=n_own == 1,
                                layout=rr.layout, over_limit=rr.over_limit)
                    dst.add(meta, ft.code_logits[:ft.n_opt].numpy(),
                            None if ft.final is None else ft.final[fi].float().numpy(),
                            None if ft.opts is None else ft.opts[:, oi].float().numpy())
                seen += nq
            dt = time.time() - t0
            peak = f" | peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if cuda else ""
            print(f"{seen:,} questions | {tok_total / max(dt, 1e-9):,.0f} backbone tokens/s | {dt / 60:.1f} min{peak}", flush=True)
            if args.limit and seen >= args.limit:
                break
    w.flush()
    if w2 is not None:
        w2.flush()
    info_path = Path(args.out) / "info.json"
    if tok_total == 0 and info_path.exists():            # nothing left to do: keep the numbers of the real run
        print(f"already complete: {seen:,} questions"); return
    # after a resume, tokens, seconds and the layout / dropped counts cover this session only (the speed is still right)
    info.update(questions=seen, resumed_after=skip, backbone_tokens=tok_total, seconds=round(time.time() - t0, 1),
                tokens_per_second=round(tok_total / max(time.time() - t0, 1e-9)),
                tokenizer_state_count_mean_rel_diff=round(sum(tok_diff) / max(1, len(tok_diff)), 5),
                layouts_used=dict(used), dropped=dict(dropped), float16=w.stats(),
                gpu=torch.cuda.get_device_name(0) if cuda else None,
                gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1) if cuda else None,
                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if cuda else None)
    json.dump(info, open(info_path, "w"), indent=1)
    push(args.out, args.mirror, ["info.json"])
    if w2 is not None:                                   # the mirrored cache: same run, its own totals
        info2.update({k: info[k] for k in ("questions", "resumed_after", "seconds", "tokens_per_second",
                                           "tokenizer_state_count_mean_rel_diff", "layouts_used", "dropped", "gpu",
                                           "gpu_total_gb", "peak_gpu_gb")},
                     backbone_tokens=alt_tok_total_box[0], float16=w2.stats(),
                     note="written by the run of shared_preamble_with: its backbone_tokens already include these answer blocks")
        json.dump(info2, open(Path(args.alt_out) / "info.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
