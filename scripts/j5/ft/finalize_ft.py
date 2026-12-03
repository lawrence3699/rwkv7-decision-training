"""Everything that is decided AFTER a full fine-tune: which weights ship, the temperatures, one option order or two.

    python scripts/j5/ft/finalize_ft.py --run runs/ft29-main --out runs/ft29-main/final \
        [--candidates best,last-raw,last-ema] [--average p075,p100]
    python scripts/j5/ft/finalize_ft.py --run runs/ft29-main --parity-only --parity 400      # -> <run>/parity.json

  candidates   snapshot directories of the run (train_ft.py writes snap/best, snap/last-raw, snap/last-ema and one
               per progress mark). `--average a,b,...` adds the plain mean of those snapshots as one more candidate.
  choice       the candidate with the best selection score (j5ft.evalft.selection_score: our dev set + the
               public-dataset tasks of the held-out half 1), read through the SERVING path. The held-out half 2,
               the long set and every Decision Index row stay out of it.
               Each candidate's score is written to <run>/finalize_scores.json as soon as it is read (with the
               sha256 of its weights and the subsampling): a second start does not read a candidate again.
  temperature  fitted on the calibration set for the chosen weights (j5head.evalkit.fit_temperatures: accepted per
               question type only if it helps on the half it was not fitted on).
  orders       the held-out half 1 is read in both option orders; averaging the two becomes the default only if it
               gains at least --two-order-gain accuracy over tasks (it doubles the answer-block cost).
  parity       with --parity N: the fp32 training weights of the run's last state, read through the TRAINING path
               (the run's own WKV function), against the exported last-raw directory read through the serving path,
               on N held-out questions: mean probability difference per shown option (gate 0.005, as
               scripts/j5/head/check_serving.py) and how close the calls were where the answer changed (gate: top-2
               gap below 0.05). `--parity-only` does this and nothing else (it needs no choice of weights, so it can
               run next to the choice on the same card).

Writes <out>/ (the chosen model directory + jev_readout.json: rendering, temperatures, orders) and <out>/finalize.json.
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import numpy as np
import torch

from j5head.backbone import FrozenBackbone
from j5head.layout import CTX_LIMIT, cue_code_ids
from j5head.loading import frozen_codes, load_backbone
from j5head.metrics import softmax
from j5ft.ckpt import export_model, find_state
from j5ft.evalft import fit_temperatures, quick, read_split, selection_score, two_order_average
from j5ft.model import TrainableRwkv, prepare_trainable


def average_snapshots(dirs: list[Path], out: Path, dtype) -> None:
    from safetensors.torch import load_file
    total = None
    for d in dirs:
        w = load_file(str(d / "model.safetensors"))
        total = {k: v.float() for k, v in w.items()} if total is None else {k: total[k] + w[k].float() for k in total}
    man = json.load(open(dirs[0] / "ft_manifest.json"))
    export_model({k: v / len(dirs) for k, v in total.items()}, out, str(dirs[0]),
                 {**{k: man[k] for k in ("base", "base_revision", "run", "layout", "cue", "opt_rule") if k in man},
                  "which": "average", "averaged": [d.name for d in dirs],
                  "averaged_sha256": [json.load(open(d / "ft_manifest.json")).get("weights_sha256") for d in dirs]}, dtype)


def load_json(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--candidates", default="best,last-raw,last-ema"); ap.add_argument("--average", default="")
    ap.add_argument("--corpus", default=str(ROOT / "data" / "pool-j5" / "head-corpus-v3"))
    ap.add_argument("--dev-every", type=int, default=6); ap.add_argument("--sel-every", type=int, default=2)
    ap.add_argument("--cal-every", type=int, default=1); ap.add_argument("--two-order-gain", type=float, default=0.005)
    ap.add_argument("--parity", type=int, default=0, help="questions for the training-weights vs export comparison (0 = skip)")
    ap.add_argument("--parity-only", action="store_true", help="only that comparison; writes <run>/parity.json")
    ap.add_argument("--max-pre-tokens", type=int, default=40000); ap.add_argument("--max-ans-tokens", type=int, default=16000)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    snap = run / "snap"
    setup = json.load(open(run / "setup.json"))
    lay, cue, rule = setup["plan"]["layout"], setup["plan"]["cue"], setup["plan"]["opt_rule"]
    dtype = torch.float32 if args.tiny_ref_dir else torch.bfloat16
    kw = dict(layout=lay, cue=cue, opt_rule=rule, max_tokens=CTX_LIMIT, max_pre_tokens=args.max_pre_tokens,
              max_ans_tokens=args.max_ans_tokens)
    corpus = Path(args.corpus)

    def free():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reader_for(model_dir: Path):
        model, enc = load_backbone(str(model_dir), None, args.device, args.tiny_ref_dir)
        codes, _ = frozen_codes(enc)
        return FrozenBackbone(model, taps=[model.config.num_hidden_layers], code_token_ids=cue_code_ids(enc, codes, cue)), enc, codes

    def parity_check():
        """The training weights against their export (see the head of this file)."""
        from safetensors.torch import load_file
        st_dir = find_state(run)
        if st_dir is None or not (snap / "last-raw" / "model.safetensors").exists():
            return "skipped: needs the run's last state and snap/last-raw"
        every = max(1, 13597 // args.parity)
        rdb, enc, codes = reader_for(snap / "last-raw")
        b = read_split(rdb, enc, codes, str(corpus / "heldout_sel.jsonl"), every=every, **kw)
        del rdb; free()
        model, enc = load_backbone(setup["model"]["base"], None if args.tiny_ref_dir else setup["revision"], args.device,
                                   args.tiny_ref_dir)
        prepare_trainable(model, setup["model"].get("wkv", "chunked"))
        model.load_state_dict(load_file(str(st_dir / "model.safetensors"), device=str(next(model.parameters()).device)))
        tm = TrainableRwkv(model.eval(), cue_code_ids(enc, codes, cue), amp=setup["model"]["amp"], checkpointing=False)
        a = read_split(tm, enc, codes, str(corpus / "heldout_sel.jsonl"), every=every, **kw)
        Pa, Pb = softmax(a["Z"], a["M"]), softmax(b["Z"], b["M"])
        flip = Pa.argmax(-1) != Pb.argmax(-1)
        top2 = np.sort(Pa, -1)[:, -1] - np.sort(Pa, -1)[:, -2]
        p = {"questions": int(len(Pa)), "state": st_dir.name, "wkv": setup["model"].get("wkv", "chunked"),
             "mean_abs_prob_diff": float(np.abs(Pa - Pb).sum() / a["M"].sum()),
             "max_abs_prob_diff": float(np.abs(Pa - Pb).max()), "answers_changed": int(flip.sum()),
             "largest_top2_gap_where_changed": float(top2[flip].max()) if flip.any() else 0.0}
        p["pass"] = bool(p["mean_abs_prob_diff"] <= 0.005 and p["largest_top2_gap_where_changed"] < 0.05)
        print(f"training weights vs export on {p['questions']} questions: mean probability difference {p['mean_abs_prob_diff']:.5f}, "
              f"{p['answers_changed']} answers changed (largest top-2 gap there {p['largest_top2_gap_where_changed']:.4f}) -> "
              f"{'PASS' if p['pass'] else 'FAIL'}", flush=True)
        return p

    if args.parity_only:
        json.dump({"parity": parity_check()}, open(run / "parity.json", "w"), indent=1)
        print(f"parity file: {run / 'parity.json'}", flush=True)
        return
    if not args.out:
        raise SystemExit("--out is required (the final model directory)")
    out = Path(args.out)
    names = [n for n in args.candidates.split(",") if n and (snap / n / "model.safetensors").exists()]
    if args.average:
        parts = [snap / n for n in args.average.split(",") if n]
        missing = [p.name for p in parts if not (p / "model.safetensors").exists()]
        if missing:
            raise SystemExit(f"--average: no snapshot {missing}")
        have = load_json(snap / "average" / "ft_manifest.json") or {}
        want_sha = [(load_json(p / "ft_manifest.json") or {}).get("weights_sha256") for p in parts]
        if have.get("averaged") == [p.name for p in parts] and have.get("averaged_sha256") == want_sha:
            print(f"average of {args.average}: already there", flush=True)
        else:
            average_snapshots(parts, snap / "average", dtype)
            print(f"average of {args.average}: written", flush=True)
        if "average" not in names:
            names.append("average")
    if not names:
        raise SystemExit(f"no candidate snapshot under {snap}")

    # ---- 1. the choice (a candidate read by an earlier start of this script is not read again)
    res = {"run": str(run), "candidates": {}, "subsampling": {"dev_every": args.dev_every, "sel_every": args.sel_every,
                                                              "cal_every": args.cal_every}}
    cache_path = run / "finalize_scores.json"
    cache = load_json(cache_path) or {}
    sels, best = {}, None
    for n in names:
        sha = (load_json(snap / n / "ft_manifest.json") or {}).get("weights_sha256")
        c = cache.get(n) or {}
        if sha and c.get("weights_sha256") == sha and c.get("dev_every") == args.dev_every and c.get("sel_every") == args.sel_every:
            sc = c["score"]; note = " (read by an earlier start)"
        else:
            rd, enc, codes = reader_for(snap / n)
            dev = read_split(rd, enc, codes, str(corpus / "dev_seen.jsonl"), every=args.dev_every, **kw)
            sel = read_split(rd, enc, codes, str(corpus / "heldout_sel.jsonl"), every=args.sel_every, **kw)
            sc = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in selection_score(dev, sel).items()}
            note = ""
            sels[n] = sel
            cache[n] = {"weights_sha256": sha, "dev_every": args.dev_every, "sel_every": args.sel_every, "score": sc}
            json.dump(cache, open(cache_path, "w"), indent=1)
            del rd, dev; free()
        res["candidates"][n] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in sc.items()}
        print(f"candidate {n:10s} score {100 * sc['score']:.2f} (all held-out {100 * sc['score_all']:.2f}) | dev acc {sc['dev_acc']:.4f} "
              f"| held-out acc {sc['sel_acc']:.4f}{note}", flush=True)
        if best is None or (sc["score"], sc["neg_nll"]) > best[1]:
            best = (n, (sc["score"], sc["neg_nll"]))
    chosen = best[0]; res["chosen"] = chosen
    print(f"chosen: {chosen}", flush=True)

    # ---- 2. temperatures and option orders, for the chosen weights
    rd, enc, codes = reader_for(snap / chosen)
    cal = read_split(rd, enc, codes, str(corpus / "cal.jsonl"), every=args.cal_every, **kw)
    temps = fit_temperatures(cal["Z"], cal["G"], cal["M"], cal["metas"])
    sel = sels.get(chosen)                       # the given order was read for the choice (same file, same subsample)
    if sel is None:
        sel = read_split(rd, enc, codes, str(corpus / "heldout_sel.jsonl"), every=args.sel_every, **kw)
    sels.clear()
    sel["rev"] = read_split(rd, enc, codes, str(corpus / "heldout_sel.jsonl"), every=args.sel_every, perm="reverse", **kw)
    one, two = quick(sel), quick(two_order_average(sel))
    acc = lambda q: (q.get("macro") or q["all"]).get("acc")       # noqa: E731
    gain = acc(two) - acc(one)
    orders = "given,reverse" if gain >= args.two_order_gain else "given"
    res.update(temperature=temps, two_orders={"one_order_acc": acc(one), "two_orders_acc": acc(two), "gain": gain,
                                              "threshold": args.two_order_gain}, orders=orders)
    print(f"two option orders: {100 * acc(one):.2f} -> {100 * acc(two):.2f} over tasks ({100 * gain:+.2f}) -> orders = {orders}", flush=True)
    print("temperatures: " + ", ".join(f"{q}: {t['form']} a={t['a']} b={t['b']}" for q, t in temps.items()), flush=True)
    del rd; free()

    # ---- 3. the training weights against their export
    if args.parity:
        res["parity"] = parity_check()

    # ---- 4. the directory that ships
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(snap / chosen, out)
    json.dump({"layout": lay, "cue": cue, "opt_rule": rule, "context_limit": CTX_LIMIT, "option_codes": len(codes),
               "temperature": temps, "orders": orders, "chosen_from": chosen, "run": setup.get("name")},
              open(out / "jev_readout.json", "w"), indent=1)
    json.dump(res, open(out / "finalize.json", "w"), indent=1)
    print(f"final model directory: {out}", flush=True)


if __name__ == "__main__":
    main()
