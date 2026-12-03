"""GGUF builds of RWKV7-Decision-2.9B against the PyTorch reference, on our own held-out rows (never Decision Index
suite rows). GPU VM. Three steps, each writes a file:

    gguf_parity.py fixtures  --out val/fixtures.jsonl                       seeded draw from the held-out files
    gguf_parity.py reference --model <final dir> --fixtures ... --out val/reference.json
    gguf_parity.py gguf      --gguf X.gguf --binary build/rwkv7-score --model-dir <final dir + vocab> --fixtures ... --out val/X.json
    gguf_parity.py compare   --reference val/reference.json --runs val/F16.json val/Q8_0.json ... --out val/parity.json

Reference = the evaluated scorer (j5ft.di_engine.FtEngine: bfloat16 on CUDA, both option orders, calibrated
temperatures). A GGUF run = rwkv7_decision_gguf.Rwkv7DecisionGGUF: the same rendering / orders / temperatures, the
forward pass by llama.cpp. Both answer the same internal requests through the same Predictor code.
Gates (written down before any GGUF file of this model was built: release-prep/GGUF_GATES.md) are applied by `compare`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

GATES = {  # format: (min top-1 agreement or None, max |dNLL| or None, max accuracy drop in points)
    "F16": (0.99, 0.02, 0.3), "Q8_0": (0.98, 0.02, 0.3), "Q6_K": (None, None, 0.5), "Q5_K_M": (None, None, 1.0), "Q4_K_M": (None, None, 1.0),
}


def read_requests(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def fixtures(a):
    rng = random.Random(20261202)
    out, stats = [], {}
    for name, path, want, lo, hi in (("unseen", a.gate, a.n_unseen, 0, 4096), ("seen", a.dev, a.n_seen, 0, 4096), ("long", a.long, a.n_long, 4097, 30000)):
        rows = [r for r in read_requests(path) if lo <= (r.get("n_tok_state") or 0) <= hi and r.get("questions")
                and all(q.get("gold") and 2 <= len(q["options"]) <= 255 for q in r["questions"])]
        rng.shuffle(rows)
        rows = rows[:want]
        for r in rows:
            out.append({"rid": r["rid"], "part": name, "state": r["state"],
                        "questions": [{"id": q["id"], "ins": q["ins"], "options": q["options"], "qtype": q["qtype"], "gold": q["gold"]} for q in r["questions"]]})
        stats[name] = {"requests": len(rows), "questions": sum(len(r["questions"]) for r in rows), "source": Path(path).name}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    json.dump({"sha256": sha, "parts": stats, "seed": 20261202}, open(str(a.out) + ".stats.json", "w"), indent=1)
    print(json.dumps({"fixtures": a.out, "sha256": sha[:16], **stats}))


def run(pred, reqs, label, info):
    t0, probs, tokens = time.time(), [], 0
    for i, r in enumerate(reqs):
        p = pred([{"state": r["state"], "questions": [{k: q[k] for k in ("ins", "options", "qtype")} for q in r["questions"]]}])[0]
        probs.append(p); tokens += pred.last_info[0]["n_tokens"]
        if (i + 1) % 100 == 0:
            print(f"[{label}] {i + 1}/{len(reqs)} requests, {time.time() - t0:.0f}s", flush=True)
    return {"label": label, "seconds": round(time.time() - t0, 1), "tokens": tokens, "info": info, "probs": probs}


def reference(a):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # scripts/release: rwkv7_decision.py provides the
    from rwkv7_decision import _reference_engine                       # kit's two base names when the kit is absent
    FtEngine = _reference_engine()
    reqs = list(read_requests(a.fixtures))
    e = FtEngine(model=a.model, readout=str(Path(a.model) / "jev_readout.json"), max_ans_tokens="8000", **({"device": a.device} if a.device else {}),
                 **({"tiny_ref_dir": a.tiny_ref_dir} if a.tiny_ref_dir else {}))
    out = run(e.pred, reqs, "reference", {"provenance": e.provenance, "runtime": e.runtime()})
    json.dump(out, open(a.out, "w"))
    print(json.dumps({"reference": a.out, "requests": len(reqs), "seconds": out["seconds"], "tokens": out["tokens"]}))


def gguf(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rwkv7_decision_gguf import Rwkv7DecisionGGUF
    reqs = list(read_requests(a.fixtures))
    m = Rwkv7DecisionGGUF(a.gguf, binary=a.binary, model_dir=a.model_dir, ngl=a.ngl, threads=a.threads)
    try:
        out = run(m.engine.pred, reqs, Path(a.gguf).name, {"provenance": m.engine.provenance, "server": m.server.info,
                                                           "gguf_bytes": Path(a.gguf).stat().st_size})
    finally:
        m.close()
    json.dump(out, open(a.out, "w"))
    print(json.dumps({"gguf": a.gguf, "requests": len(reqs), "seconds": out["seconds"], "tokens": out["tokens"]}))


def compare(a):
    reqs = list(read_requests(a.fixtures))
    ref = json.load(open(a.reference))

    def table(run_):
        rows = []
        for r, pr, pg in zip(reqs, ref["probs"], run_["probs"]):
            for q, p0, p1 in zip(r["questions"], pr, pg):
                gold = set(q["gold"])
                top0, top1 = max(range(len(p0)), key=p0.__getitem__), max(range(len(p1)), key=p1.__getitem__)
                rows.append({"part": r["part"], "agree": top0 == top1, "dp": max(abs(x - y) for x, y in zip(p0, p1)),
                             "acc0": top0 in gold, "acc1": top1 in gold,
                             "nll0": -math.log(max(sum(p0[g] for g in gold), 1e-12)), "nll1": -math.log(max(sum(p1[g] for g in gold), 1e-12))})
        return rows

    def summ(rows):
        n = len(rows)
        return {"n": n, "top1_agree": sum(r["agree"] for r in rows) / n, "max_abs_dp": max(r["dp"] for r in rows),
                "mean_max_abs_dp": sum(r["dp"] for r in rows) / n,
                "acc_reference": sum(r["acc0"] for r in rows) / n, "acc_format": sum(r["acc1"] for r in rows) / n,
                "nll_reference": sum(r["nll0"] for r in rows) / n, "nll_format": sum(r["nll1"] for r in rows) / n}

    out = {"fixtures": json.load(open(str(a.fixtures) + ".stats.json")), "reference": {k: ref[k] for k in ("seconds", "tokens", "info")}, "formats": {}}
    ok_all = True
    for path in a.runs:
        r = json.load(open(path))
        fmt = next((k for k in GATES if Path(path).stem.endswith(k) or k in r["label"]), Path(path).stem)
        rows = table(r)
        short = [x for x in rows if x["part"] != "long"]
        s = {"all": summ(rows), "gate_rows": summ(short), "long_rows": summ([x for x in rows if x["part"] == "long"]) if any(x["part"] == "long" for x in rows) else None,
             "seconds": r["seconds"], "gguf_bytes": r["info"].get("gguf_bytes")}
        g = s["gate_rows"]
        min_agree, max_dnll, max_drop = GATES.get(fmt, (None, None, None))
        drop = 100 * (g["acc_reference"] - g["acc_format"]); dnll = g["nll_format"] - g["nll_reference"]
        checks = {"top1_agree": None if min_agree is None else g["top1_agree"] >= min_agree,
                  "abs_dnll": None if max_dnll is None else abs(dnll) <= max_dnll,
                  "accuracy_drop": None if max_drop is None else drop <= max_drop}
        s.update(accuracy_drop_points=drop, dnll=dnll, gates={"min_top1_agree": min_agree, "max_abs_dnll": max_dnll, "max_accuracy_drop_points": max_drop},
                 checks=checks, passed=all(v is not False for v in checks.values()))
        ok_all = ok_all and s["passed"]
        out["formats"][fmt] = s
        print(f"{fmt:8s} n {g['n']} | agree {g['top1_agree']:.4f} | mean max|dp| {g['mean_max_abs_dp']:.4f} | acc {100 * g['acc_format']:.2f} (ref {100 * g['acc_reference']:.2f}, drop {drop:+.2f}) | dNLL {dnll:+.4f} | {'PASS' if s['passed'] else 'FAIL'} {checks}")
    out["all_passed"] = ok_all
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixtures")
    f.add_argument("--gate", default="data/pool-j5/head-corpus-v3/heldout_gate.jsonl"); f.add_argument("--dev", default="data/pool-j5/head-corpus-v3/dev_seen.jsonl")
    f.add_argument("--long", default="data/pool-j5/head-corpus-v3/long_eval.jsonl")
    f.add_argument("--n-unseen", type=int, default=450); f.add_argument("--n-seen", type=int, default=450); f.add_argument("--n-long", type=int, default=40)
    f.add_argument("--out", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--model", required=True); r.add_argument("--fixtures", required=True); r.add_argument("--out", required=True)
    r.add_argument("--device", default=None); r.add_argument("--tiny-ref-dir", default=None)
    g = sub.add_parser("gguf")
    g.add_argument("--gguf", required=True); g.add_argument("--binary", required=True); g.add_argument("--model-dir", required=True)
    g.add_argument("--fixtures", required=True); g.add_argument("--out", required=True)
    g.add_argument("--ngl", type=int, default=999); g.add_argument("--threads", type=int, default=8)
    c = sub.add_parser("compare")
    c.add_argument("--reference", required=True); c.add_argument("--runs", nargs="+", required=True); c.add_argument("--fixtures", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fixtures": fixtures, "reference": reference, "gguf": gguf, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
