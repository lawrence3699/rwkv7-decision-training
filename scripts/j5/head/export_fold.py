"""Merge a trained 'fold' output block into the model's own output matrix, and prove the merge changes nothing else.

The fold level only adds a correction to the 255 option-code rows of the LM head. It can therefore be shipped as
  (a) a small file holding those 255 rows in fp32 (always written: folded_rows.pt), or
  (b) a full model directory whose output matrix carries the rows (--save-model, Colab only), which any stock
      runtime answers with directly: no extra code, no extra file.

What a weight matrix can carry: the correction, the shrink factor (it scales the correction) and ONE global
temperature (--temperature T divides the 255 rows by T; it only means something to a reader that normalises over
the option codes). What it cannot carry: per-type / per-option-count temperatures and the per-bucket fallback to
the stock readout; both depend on the question. If the report has them they are listed in export_report.json and
the folded model is compared with the head WITHOUT them (so form (b) is the less calibrated release).

Checks (export_report.json; --strict makes a failed gate a non-zero exit code)
  1. the output matrix is not the embedding matrix (a shared matrix must not be edited)
  2. every row that is not an option code is bit-for-bit unchanged
  3. end to end on --requests: the patched model read with NO head  vs  the stock model + head (fp32 correction)
     -> argmax agreement and mean / max |dp|. In bf16 the rounding of the 255 patched rows is the whole difference.
  4. (--save-model) the directory is loaded again: rows as written, embedding untouched, matrices still separate

    python scripts/j5/head/export_fold.py --revision <commit> --head runs/fold/output_block.pt \
        --report runs/fold/report.json --requests /content/corpus/heldout_gate.jsonl --limit 2000 --out runs/fold/export
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import numpy as np
import torch
from extract_features import load_model
from j5head.heads import QTYPES, fold_into_lm_head, folded_rows
from j5head.layout import cue_code_ids
from j5head.loading import DEFAULT_MODEL, frozen_codes
from j5head.predict import Predictor, load_head

GATE_AGREE, GATE_DP = 0.995, 0.02            # argmax agreement and mean |dp| of the patched model vs the head


def read_units(path: str, limit: int) -> list[dict]:
    out = []
    for line in open(path, encoding="utf-8"):
        req = json.loads(line)
        out.append({"state": req["state"], "questions": [{"ins": q["ins"], "options": q["options"], "qtype": q["qtype"]}
                                                         for q in req["questions"]]})
        if limit and len(out) >= limit:
            break
    return out


def answer_all(pred: Predictor, reqs: list[dict], batch: int) -> list[np.ndarray]:
    out = []
    for s in range(0, len(reqs), batch):
        for probs in pred(reqs[s:s + batch]):
            out.extend(np.asarray(p, dtype=np.float64) for p in probs)
    return out


def compare(a: list[np.ndarray], b: list[np.ndarray]) -> dict:
    dp = np.concatenate([np.abs(x - y) for x, y in zip(a, b)])
    same = sum(int(np.argmax(x) == np.argmax(y)) for x, y in zip(a, b))
    return {"questions": len(a), "argmax_agreement": round(same / max(len(a), 1), 5),
            "mean_abs_dp": float(dp.mean()), "max_abs_dp": float(dp.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--revision", default=None)
    ap.add_argument("--head", required=True, help="output_block.pt of a fold run")
    ap.add_argument("--report", default=None, help="report.json next to it (shrink factor; lists what cannot be folded)")
    ap.add_argument("--shrink", type=float, default=None, help="override the shrink factor of the report")
    ap.add_argument("--temperature", type=float, default=1.0, help="one global temperature folded into the rows")
    ap.add_argument("--requests", required=True, help="requests file for the end-to-end comparison")
    ap.add_argument("--limit", type=int, default=2000); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-model", default=None, help="also write the full patched model here (Colab only: 14 GB)")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.head, map_location="cpu", weights_only=True)
    if ck.get("mode") != "fold":
        raise SystemExit(f"only a fold head can be merged into the output matrix (this one is '{ck.get('mode')}')")
    rep = json.load(open(args.report)) if args.report else {}
    shrink = float(rep.get("shrink", 1.0)) if args.shrink is None else args.shrink
    T = args.temperature

    model, enc, revision = load_model(args)
    core = getattr(model, "rwkv7", model)
    W, E = model.head.weight, core.emb.weight
    if W.data_ptr() == E.data_ptr() or model.head.bias is not None:
        raise SystemExit("the output matrix is shared with the embedding (or has a bias): do not fold, ship the head file")
    codes, _ = frozen_codes(enc)
    ids = cue_code_ids(enc, codes, ck["cue"])
    idx = torch.tensor(ids, dtype=torch.long, device=W.device)
    head, _ = load_head(args.head, W.device)
    rows = folded_rows(head, W, ids, shrink, T)                                  # fp32 [255, hidden]
    reqs = read_units(args.requests, args.limit)

    # references, with the stock matrix: the untouched model, and the model + head (correction applied in fp32)
    kw = dict(layout=ck["layout"], cue=ck["cue"], opt_rule=ck.get("opt_rule") or "raw")
    ref_report = {"shrink": shrink, "temperature": {q: {"a": math.log(T), "b": 0.0} for q in QTYPES}}
    p_stock = answer_all(Predictor(model, enc, **kw), reqs, args.batch)
    p_head = answer_all(Predictor(model, enc, head=args.head, report=ref_report, **kw), reqs, args.batch)

    # patch the matrix in place and read the model with no head at all
    new_w = fold_into_lm_head(head, W, ids, shrink, T)
    other = torch.ones(W.shape[0], dtype=torch.bool, device=W.device); other[idx] = False
    untouched = bool(torch.equal(new_w[other], W.detach()[other]))
    emb_rows = E.detach()[idx].clone()
    with torch.no_grad():
        W.copy_(new_w)
    p_fold = answer_all(Predictor(model, enc, **kw), reqs, args.batch)

    res = {
        "model": args.model, "revision": revision, "head": str(args.head), "dtype": str(W.dtype).replace("torch.", ""),
        "layout": ck["layout"], "cue": ck["cue"], "opt_rule": ck.get("opt_rule") or "raw", "shrink": shrink,
        "global_temperature": T,
        "not_folded": {"per_type_temperature": rep.get("temperature") or None, "stock_buckets": rep.get("stock_buckets") or []},
        "rows_changed": len(ids), "other_rows_bit_identical": untouched,
        "largest_row_change": float((rows - new_w[idx].float()).abs().max()),   # rounding into the matrix's precision
        "head_vs_stock": compare(p_head, p_stock),                              # how much the head moves answers at all
        "folded_vs_head": compare(p_fold, p_head),
    }
    torch.save({"token_ids": ids, "codes": codes, "rows": rows.cpu(), "model": args.model, "revision": revision,
                "layout": ck["layout"], "cue": ck["cue"], "opt_rule": ck.get("opt_rule") or "raw", "shrink": shrink,
                "global_temperature": T}, out / "folded_rows.pt")
    if args.save_model:
        model.save_pretrained(args.save_model)
        again = type(model).from_pretrained(args.save_model, dtype=W.dtype)
        w2, e2 = again.head.weight, getattr(again, "rwkv7", again).emb.weight
        res["saved_model"] = {
            "path": str(args.save_model),
            "rows_as_written": bool(torch.equal(w2.detach()[idx.cpu()], new_w[idx].cpu())),
            "embedding_rows_untouched": bool(torch.equal(e2.detach()[idx.cpu()], emb_rows.cpu())),
            "matrices_separate": w2.data_ptr() != e2.data_ptr(),
        }
    f = res["folded_vs_head"]
    ok = untouched and f["argmax_agreement"] >= GATE_AGREE and f["mean_abs_dp"] <= GATE_DP and \
        all(res.get("saved_model", {"x": True}).get(k, True) for k in ("rows_as_written", "embedding_rows_untouched", "matrices_separate"))
    res["gate"] = {"argmax_agreement_min": GATE_AGREE, "mean_abs_dp_max": GATE_DP, "passed": bool(ok)}
    json.dump(res, open(out / "export_report.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("dtype", "shrink", "global_temperature", "other_rows_bit_identical",
                                          "largest_row_change", "head_vs_stock", "folded_vs_head", "gate")}, indent=1))
    if "saved_model" in res:
        print("saved model:", json.dumps(res["saved_model"]))
    if args.strict and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
