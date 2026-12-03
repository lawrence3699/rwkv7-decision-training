"""Score one model on the project's own evaluation splits, through the SERVING path (bf16 weights, the model's own
forward, preamble read once and forked): the untrained base model, or a fine-tune exported by train_ft.py.

    python scripts/j5/ft/eval_ft.py --model RWKV/RWKV7-G1l-2.9B-20261031 --revision <commit> --out runs/ft29-s1/base
    python scripts/j5/ft/eval_ft.py --model runs/ft29-pilot/snap/p100 --out runs/ft29-pilot/eval/p100

  --sets       name:every pairs. dev = dev_seen (seen sources), sel / gate = the two held-out halves, long = long
               materials, cal = calibration set (temperatures are fitted on it and only reported on the others),
               probe = the S0 probe sample
  --reversed   splits that are read a second time with the option order mirrored: order agreement, and the
               accuracy when the two orders are averaged (what `orders=given,reverse` serves)

Writes report.json (per split: all questions / public-dataset tasks / our own generators' tasks, per-task table,
calibration, order agreement; the selection score; speed and memory) and answers-<split>[.rev].jsonl with the
option-code logits of every question, so two models can be compared question by question later (gate_ft.py).
No Decision Index rows are read here. `--tiny-ref-dir` swaps in the tiny random model.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

import torch

from j5head.backbone import FrozenBackbone
from j5head.layout import CTX_LIMIT, cue_code_ids
from j5head.loading import DEFAULT_MODEL, frozen_codes, load_backbone, resolve_revision
from j5ft.evalft import fit_temperatures, full_report, quick, read_split, selection_score, two_order_average

SPLITS = {"dev": ("dev_seen.jsonl", "dev"), "sel": ("heldout_sel.jsonl", "sel"), "gate": ("heldout_gate.jsonl", "gate"),
          "long": ("long_eval.jsonl", "gate"), "cal": ("cal.jsonl", "cal"), "probe": ("s0_probe.jsonl", "probe")}


def dump_answers(path: Path, e: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for z, m in zip(e["Z"], e["metas"]):
            f.write(json.dumps({"rid": m["rid"], "id": m["id"], "set": m["set"], "category": m["category"], "qtype": m["qtype"],
                                "perm": m["perm"], "gold": m["gold"], "n_tok": m["n_tok"], "mass": round(m["marker_mass"], 5),
                                "z": [round(float(x), 4) for x in z[:m["n_opt"]]]}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model repo, or a directory exported by train_ft.py")
    ap.add_argument("--revision", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "pool-j5" / "head-corpus-v3"))
    ap.add_argument("--sets", default="dev:3,sel:1,gate:1,long:3,cal:1"); ap.add_argument("--reversed", default="sel,gate")
    ap.add_argument("--layout", default=None, help="default: the rendering stored in the export (ft_manifest.json), else qfirst; "
                                                    "for the UNTRAINED base of a v4 run pass the run's own (e.g. auto)")
    ap.add_argument("--cue", default=None); ap.add_argument("--opt-rule", default=None)
    ap.add_argument("--max-pre-tokens", type=int, default=40000); ap.add_argument("--max-ans-tokens", type=int, default=16000)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tiny-ref-dir", default=None)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sets = [(s.split(":")[0], int(s.split(":")[1]) if ":" in s else 1) for s in args.sets.split(",") if s]
    rev_names = {s for s in args.reversed.split(",") if s}
    unknown = [n for n, _ in sets if n not in SPLITS] + [n for n in rev_names if n not in dict(sets)]
    if unknown:
        raise SystemExit(f"unknown split(s) {unknown}: choose from {', '.join(SPLITS)} (a reversed split must also be in --sets)")

    man_file = Path(args.model) / "ft_manifest.json"         # an export is read in the rendering it was trained with
    man = json.load(open(man_file)) if man_file.exists() else {}
    for key, default in (("layout", "qfirst"), ("cue", "paren"), ("opt_rule", "v3")):
        asked = getattr(args, key)
        if asked and man.get(key) and asked != man[key]:
            raise SystemExit(f"--{key.replace('_', '-')} {asked}: this export was trained with {key} = {man[key]}")
        setattr(args, key, asked or man.get(key) or default)
    revision = "tiny-random" if args.tiny_ref_dir else resolve_revision(args.model, args.revision)
    model, enc = load_backbone(args.model, None if args.tiny_ref_dir else revision, args.device, args.tiny_ref_dir)
    codes, _ = frozen_codes(enc)
    reader = FrozenBackbone(model, taps=[model.config.num_hidden_layers], code_token_ids=cue_code_ids(enc, codes, args.cue))
    cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    kw = dict(layout=args.layout, cue=args.cue, opt_rule=args.opt_rule, max_tokens=CTX_LIMIT, max_pre_tokens=args.max_pre_tokens,
              max_ans_tokens=args.max_ans_tokens, max_seqs=args.max_seqs)

    ev, speed = {}, {}
    for name, every in sets:
        file, role = SPLITS[name]
        t0 = time.time()
        e = read_split(reader, enc, codes, str(Path(args.corpus) / file), every=every, **kw)
        e["role"] = role
        speed[name] = {"questions": len(e["metas"]), "tokens": e["tokens"], "seconds": round(time.time() - t0, 1),
                       "tokens_per_second": round(e["tokens"] / max(time.time() - t0, 1e-9))}
        dump_answers(out / f"answers-{name}.jsonl", e)
        if name in rev_names:
            e["rev"] = read_split(reader, enc, codes, str(Path(args.corpus) / file), every=every, perm="reverse", **kw)
            dump_answers(out / f"answers-{name}.rev.jsonl", e["rev"])
        ev[name] = e
        print(f"{name:5s} {len(e['metas']):>6,} questions | {speed[name]['tokens_per_second']:,} tok/s | acc "
              f"{quick(e)['all'].get('acc', float('nan')):.4f}", flush=True)

    temps = None
    if "cal" in ev:
        c = ev["cal"]; temps = fit_temperatures(c["Z"], c["G"], c["M"], c["metas"])
    res = {"model": args.model, "revision": revision, "layout": args.layout, "cue": args.cue, "opt_rule": args.opt_rule,
           "sets": dict(sets), "reversed": sorted(rev_names), "temperature": temps or {}, "speed": speed,
           "splits": full_report(ev, temps),
           "gpu": torch.cuda.get_device_name(0) if cuda else None,
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if cuda else None}
    if "dev" in ev and "sel" in ev:
        res["selection"] = selection_score(ev["dev"], ev["sel"])
    for name, e in ev.items():
        if e.get("rev") is not None:
            q = quick(two_order_average(e))
            res["splits"][name]["two_orders"] = {"all": q["all"], "macro": q.get("macro")}
    json.dump(res, open(out / "report.json", "w"), indent=1)

    for name, r in res["splits"].items():
        a, mac = r["raw"]["all"], r["raw"].get("macro") or {}
        line = (f"{name:5s} n {a.get('n', 0):>6,} acc {a.get('acc', float('nan')):.4f} (chance {a.get('chance', float('nan')):.3f}) "
                f"nll {a.get('nll', float('nan')):.4f} ece {a.get('ece', float('nan')):.4f} | over tasks: acc "
                f"{100 * mac.get('acc', float('nan')):.2f}, public {100 * (r['public'].get('macro') or {}).get('acc', float('nan')):.2f}, "
                f"own {100 * (r['own'].get('macro') or {}).get('acc', float('nan')):.2f}")
        if "order_agreement" in r:
            line += (f" | same answer in both orders {r['order_agreement']['agreement']:.4f}"
                     f" (two options {r['order_agreement_two_options']['agreement']:.4f})")
        print(line)
    if "selection" in res:
        print(f"selection score {100 * res['selection']['score']:.2f} (all held-out tasks {100 * res['selection']['score_all']:.2f})")
    print("temperatures: " + (", ".join(f"{q}: {t['form']} a={t['a']} b={t['b']}" for q, t in (temps or {}).items()) or "not fitted"))


if __name__ == "__main__":
    main()
