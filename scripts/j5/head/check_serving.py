"""Does the serving path give the numbers the trainer reported?

Part 1  serve vs train: the questions of a feature cache are answered again through `j5head.predict.Predictor`
        (text in, probabilities out) and compared with the trainer's path (cached features -> head -> shrink ->
        fallback buckets -> temperatures). Reported as argmax agreement and mean / max |dp|.
Part 2  (--engine) the Decision Index engine `j5head.di_engine.J5Engine` on hand-written requests, checked with the
        kit's own `validate`: every question type, several questions per request, option orders, more than 255
        options (two rounds), the declared-limit modes, the kit's warm-up call.
Part 3  (--fork-parity N) the state fork on the LOADED model in the precision it runs in: N requests are answered
        from the forked preamble state (batched, padded: the path everything else uses) and again with every
        question read as its own full sequence (no fork, no padding). Reported per sequence-length bucket.
        Gate: argmax agreement >= 0.995 and mean |dp| <= 0.005 (--strict makes a miss a non-zero exit code).

    python scripts/j5/head/check_serving.py --revision <commit> --cache /content/cache/sel \
        --head runs/final/output_block.pt --report runs/final/report.json --limit 2000        # on Colab, real model
    python scripts/j5/head/check_serving.py --revision <commit> --fork-parity 200 --every 9 \
        --requests /content/corpus/long_eval.jsonl --layout qfirst --cue paren --strict      # on Colab, real model
    python scripts/j5/head/check_serving.py --tiny-ref-dir <dir> --device cpu --cache <tiny cache> [...] --engine

The cache must have been extracted with --perm stored. Hidden states are cached in float16, so with a head a
difference around 1e-3 is expected; without a head (stock readout) the two paths should agree to rounding.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, str(ROOT / "di" / "kit"))

import numpy as np
import torch
from extract_features import is_solo, load_model, split_request
from j5head.backbone import FrozenBackbone
from j5head.cache import Cache
from j5head.evalkit import adjust, predict, probabilities
from j5head.heads import SET_MODES
from j5head.layout import (CTX_LIMIT, CUES, DEFAULT_CUE, DEFAULT_OPTION_RULE, LAYOUTS, OPTION_RULES, Question, cue_code_ids,
                           render_request)
from j5head.loading import DEFAULT_MODEL, frozen_codes
from j5head.predict import Predictor, load_head


def serve_vs_train(args, model, enc) -> dict:
    ck = torch.load(args.head, map_location="cpu", weights_only=True) if args.head else {}
    rep = json.load(open(args.report)) if args.report else {}
    use_opts = ck.get("mode") in SET_MODES
    cache = Cache(args.cache, load_opts=use_opts, final_taps=ck.get("taps"), opt_taps=ck.get("opt_taps") if use_opts else None)
    if cache.info.get("perm") != "stored":
        raise SystemExit("the cache must have been extracted with --perm stored")
    where = {(m["rid"], m["id"]): i for i, m in enumerate(cache.meta)}
    pred = Predictor(model, enc, head=args.head, report=rep or None, layout=cache.info["layout"], cue=cache.info["cue"],
                     max_tokens=cache.info.get("max_tokens") or None, opt_rule=cache.info.get("opt_rule") or "raw")
    # the trainer's path
    Z0, _, M = predict(None, cache, False, pred.bb.device)
    Z = Z0
    if args.head:
        head, _ = load_head(args.head, pred.bb.device)
        Z = adjust(predict(head, cache, use_opts, pred.bb.device)[0], Z0, cache.meta, float(rep.get("shrink", 1.0)),
                   rep.get("stock_buckets") or ())
    P = probabilities(Z, M, cache.meta, rep.get("temperature") or None)
    # the serving path: the same units, options handed over in the order the cache displayed them
    units = []
    for line in open(args.requests, encoding="utf-8"):
        req = json.loads(line)
        for rid, qs in split_request(req, is_solo(req["rid"], cache.info.get("solo_share", 0.0))):
            idx = [where.get((rid, q["id"])) for q in qs]
            if all(i is not None for i in idx):
                units.append((idx, {"state": req["state"], "questions": [
                    {"ins": q["ins"], "options": [q["options"][j] for j in cache.meta[i]["perm"]], "qtype": q["qtype"]}
                    for q, i in zip(qs, idx)]}))
        if args.limit and len(units) >= args.limit:
            break
    dp, same, n, fell_back = [], 0, 0, 0
    for s in range(0, len(units), args.batch):
        part = units[s:s + args.batch]
        out = pred([u[1] for u in part])
        for (idx, _), probs, info in zip(part, out, pred.last_info):
            fell_back += int(info["layout"] != cache.meta[idx[0]]["layout"])
            for i, p in zip(idx, probs):
                ref = P[i, :len(p)]
                dp.append(np.abs(np.asarray(p) - ref)); same += int(int(np.argmax(p)) == int(np.argmax(ref))); n += 1
    dp = np.concatenate(dp)
    return {"questions": n, "argmax_agreement": round(same / max(n, 1), 5), "mean_abs_dp": float(dp.mean()),
            "max_abs_dp": float(dp.max()), "units_rendered_in_another_layout": fell_back}


def engine_checks(args) -> None:
    from decision_index.engines import Unsupported
    from decision_index.engines.base import validate
    from j5head.di_engine import J5Engine

    base = {"device": args.device, "tiny_ref_dir": args.tiny_ref_dir, "revision": args.revision, "model": args.model}
    state = {"ticket": 4471, "note": "Invoice approved on day 3 by team gamma. The limit for gamma is 6000."}
    big = {f"candidate {i:03d}": None for i in range(300)}
    questions = {
        "approved": {"type": "noul", "instructions": "Was the invoice approved?"},
        "approved2": {"type": "noul", "instructions": "Was the invoice rejected?", "criteria": {"true": "it was rejected", "false": "it was not"}},
        "team": {"type": "choice", "instructions": "Which team approved it?",
                 "criteria": {"alpha": None, "beta": "the beta team", "gamma": "", "delta": {"region": "north"}}},
        "one": {"type": "choice", "instructions": "Only one option.", "criteria": {"only": None}},
    }
    configs = [("stock", {}), ("stock, 3 orders, answer_nl cue, raw options",
                               {"orders": "given,reverse,canonical", "cue": "answer_nl", "layout": "twice", "opt_rule": "raw"})]
    if args.head:
        configs += [("head", {"head": args.head, "report": args.report}),
                    ("head, 2 orders", {"head": args.head, "report": args.report, "orders": "given,canonical"})]
    for label, opt in configs:
        eng = J5Engine(**base, **opt)
        eng.warmup()
        resp, raw = eng(state=state, questions=questions)
        validate(questions, resp)
        assert resp["answers"]["one"]["probabilities"] == {"only": 1.0} and resp["usage"]["input_tokens"] > 0
        # more options than single-token codes: two rounds, a full distribution, nothing at zero
        q_big = {"big": {"type": "choice", "instructions": "Which candidate is named in the note?", "criteria": big}, "approved": questions["approved"]}
        resp, raw = eng(state=state, questions=q_big)
        validate(q_big, resp)
        p = resp["answers"]["big"]["probabilities"]
        assert len(p) == 300 and min(p.values()) > 0 and raw["two_round"] and raw["two_round"][0]["options"] == 300
        # an ordinal scale (not part of the DI suite; the kit's validate does not know the type)
        resp, _ = eng(state="A short note.", questions={"u": {"type": "score", "instructions": "Rate the urgency.", "criteria": ["low", "medium", "high"]}})
        a = resp["answers"]["u"]
        assert a["type"] == "score" and abs(sum(a["probabilities"].values()) - 1) < 1e-6 and 0 <= a["score"] <= 2 and a["legend"] == {"0": "low", "1": "medium", "2": "high"}
        print(f"engine [{label}]: ok | counters {eng.runtime()['runtime']['counters']} | provenance keys {len(eng.provenance)}")
        eng.close()
    # canonical order alone: listing the options differently must not change the answer
    eng = J5Engine(**base, orders="canonical")
    crit = {"alpha": None, "beta": "the beta team", "gamma": "the gamma team", "delta": None, "epsilon": None}
    a1, _ = eng(state=state, questions={"t": {"type": "choice", "instructions": "Which team approved it?", "criteria": crit}})
    a2, _ = eng(state=state, questions={"t": {"type": "choice", "instructions": "Which team approved it?", "criteria": dict(reversed(list(crit.items())))}})
    d = max(abs(a1["answers"]["t"]["probabilities"][k] - a2["answers"]["t"]["probabilities"][k]) for k in crit)
    assert d < 1e-5, d
    print(f"engine [canonical order]: the same answer for two listings of the options (max |dp| {d:.1e})")
    eng.close()
    # declared limits instead of the two-round path
    eng = J5Engine(**base, large="unsupported")
    try:
        eng(state=state, questions={"big": {"type": "choice", "instructions": "Which?", "criteria": big}})
        raise AssertionError("expected Unsupported")
    except Unsupported as e:
        print(f"engine [large=unsupported]: {e}")
    eng.close()


FORK_AGREE, FORK_DP = 0.995, 0.005
FORK_BUCKETS = (1024, 4096, 16384)


def fork_parity(args, model, enc) -> dict:
    """Part 3: forked + batched + padded reading against one plain sequence per question, on the loaded model."""
    codes, _ = frozen_codes(enc)
    bb = FrozenBackbone(model, taps=[model.config.num_hidden_layers], code_token_ids=cue_code_ids(enc, codes, args.cue))
    units = []
    for n, line in enumerate(open(args.requests, encoding="utf-8")):
        if n % args.every:
            continue
        req = json.loads(line)
        keep = [q for q in req["questions"] if len(q["options"]) <= len(codes)]
        if keep:
            qs = [Question(q["ins"], q["options"], None, ordered=q["qtype"] == "score") for q in keep]
            units.append(render_request(req["state"], qs, codes, enc, args.layout, args.cue, CTX_LIMIT, args.opt_rule))
        if len(units) >= args.fork_parity:
            break
    name = lambda n: next((f"<={b}" for b in FORK_BUCKETS if n <= b), f">{FORK_BUCKETS[-1]}")
    acc, flips, margins = {}, [], []
    for s in range(0, len(units), args.batch):
        batch = units[s:s + args.batch]
        feats, _ = bb.read_safe(batch, want=("code_logits",))
        for f in feats:
            r = batch[f.req]; a = r.answers[f.q]
            ref, _ = bb.read_unforked(r.flat(f.q), len(r.preamble) + a.final)
            p = torch.softmax(f.code_logits[:f.n_opt].double(), -1); q = torch.softmax(ref[:f.n_opt].double(), -1)
            top2 = torch.topk(q, min(2, f.n_opt)).values
            margin = float(top2[0] - top2[-1])                    # how close the plain read's two best options are
            margins.append(margin)
            if p.argmax() != q.argmax():
                flips.append(round(margin, 4))
            for key in ("all", name(len(r.preamble) + len(a.ids))):
                c = acc.setdefault(key, {"questions": 0, "same": 0, "dp": 0.0, "cells": 0, "max_abs_dp": 0.0})
                c["questions"] += 1; c["same"] += int(p.argmax() == q.argmax())
                c["dp"] += float((p - q).abs().sum()); c["cells"] += f.n_opt
                c["max_abs_dp"] = max(c["max_abs_dp"], float((p - q).abs().max()))
    out = {k: {"questions": c["questions"], "argmax_agreement": round(c["same"] / c["questions"], 5),
               "mean_abs_dp": c["dp"] / c["cells"], "max_abs_dp": c["max_abs_dp"]} for k, c in sorted(acc.items())}
    a = out.get("all", {"argmax_agreement": 0.0, "mean_abs_dp": 1.0})
    return {"requests": len(units), "several_questions": sum(len(r.answers) > 1 for r in units), "layout": args.layout,
            "cue": args.cue, "opt_rule": args.opt_rule, "dtype": str(next(model.parameters()).dtype).replace("torch.", ""), "by_length": out,
            # a changed answer is numerical noise when the plain read's two best options were nearly tied anyway
            "changed_answers": {"n": len(flips), "top2_margin_of_each": sorted(flips),
                                "questions_with_margin_below_0.05": sum(m < 0.05 for m in margins)},
            "gate": {"argmax_agreement_min": FORK_AGREE, "mean_abs_dp_max": FORK_DP,
                     "passed": bool(a["argmax_agreement"] >= FORK_AGREE and a["mean_abs_dp"] <= FORK_DP)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--revision", default=None)
    ap.add_argument("--cache", default=None, help="feature cache to answer again (its info.json names the requests file)")
    ap.add_argument("--requests", default=None, help="requests file, when it moved since the cache was written")
    ap.add_argument("--head", default=None); ap.add_argument("--report", default=None)
    ap.add_argument("--limit", type=int, default=2000, help="units to answer again (0 = all)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--engine", action="store_true", help="also run the Decision Index engine checks")
    ap.add_argument("--fork-parity", type=int, default=0, help="requests for the fork-vs-plain check (needs --requests)")
    ap.add_argument("--every", type=int, default=1, help="fork parity: every K-th request of the file")
    ap.add_argument("--layout", default="qfirst", choices=LAYOUTS); ap.add_argument("--cue", default=DEFAULT_CUE, choices=list(CUES))
    ap.add_argument("--opt-rule", default=DEFAULT_OPTION_RULE, choices=OPTION_RULES)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None)
    args = ap.parse_args()
    if args.head and not args.report:
        raise SystemExit("--head needs --report")
    if args.cache:
        args.requests = args.requests or json.load(open(Path(args.cache) / "info.json"))["requests"]
        model, enc, _ = load_model(args)
        res = serve_vs_train(args, model, enc)
        print("serve vs train:", json.dumps(res))
        del model
    if args.fork_parity:
        if not args.requests:
            raise SystemExit("--fork-parity needs --requests")
        model, enc, _ = load_model(args)
        res = fork_parity(args, model, enc)
        print("fork parity:", json.dumps(res, indent=1))
        del model
        if args.strict and not res["gate"]["passed"]:
            raise SystemExit(1)
    if args.engine:
        engine_checks(args)


if __name__ == "__main__":
    main()
