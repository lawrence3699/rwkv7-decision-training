"""Checks on the BUILT folder release/RWKV7-Decision-7.2B-OutputBlock/ (no GPU, the 7.2B backbone is never loaded):

  hashes    the shipped weight file is the kept block (manifest.json, readout.json, the constant of the build script)
  recompute the shipped weights + the shipped scorer (src/ of the release folder, first on sys.path) recompute the
            held-out tables from the cached features of the test half and the long documents on CPU, against
            validation/heldout_results.json (float16 cache -> float32 CPU arithmetic: small tolerances)
  tiny      rwkv7_output_block.py, run from a copy of the release folder with a random block of the same kind for a
            4-layer test model: block / no block, one and two option orders, several questions per request, a wrong
            sha256 and a wrong size are refused, provenance counts the block's parameters
  parity    the 2026-11-26 scorer (the code the trial ran with) and the shipped scorer give the same probabilities on
            the tiny model with the same random block (separate processes)

    .venv/bin/python scripts/release/check_output_block_release.py --features <dir with gate/ and long/> \
        --old-src runs/2026-12-03-output-block-release/code-2026-11-26/src --tiny-ref <dir with rwkv7_ref/> \
        --out runs/2026-12-03-output-block-release/validation/release_checks.json
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

P = Path(__file__).resolve().parents[2]
REL = P / "release" / "RWKV7-Decision-7.2B-OutputBlock"
WORKER = r'''
import json, sys, types
from pathlib import Path
mode, src, tiny, folder, req_path = sys.argv[1:6]
if mode == "runscript":
    sys.path.insert(0, folder)
    import rwkv7_output_block as rob
    assert Path(rob.__file__).resolve().parent == Path(folder).resolve()
    reqs = json.load(open(req_path))
    out = {}
    for orders in ("given", "given,reverse"):
        m = rob.Rwkv7OutputBlock(folder, device="cpu", orders=orders, tiny_ref_dir=tiny)
        import j5head
        assert Path(j5head.__file__).resolve().is_relative_to(Path(folder).resolve()), j5head.__file__
        prov = m.provenance
        out[orders] = {"answers": [m.decide(r["state"], r["questions"])["answers"] for r in reqs],
                       "trained_parameters": prov["output_block"]["trained_parameters"], "sha256": prov["output_block"]["sha256"],
                       "orders": prov["orders"], "name": m.engine.name, "layout": prov["layout"], "cue": prov["cue"], "opt_rule": prov["opt_rule"]}
    m0 = rob.Rwkv7OutputBlock(folder, device="cpu", block=False, tiny_ref_dir=tiny)
    out["no_block"] = {"answers": [m0.decide(r["state"], r["questions"])["answers"] for r in reqs], "name": m0.engine.name,
                       "output_block": m0.provenance["output_block"], "temperature": m0.provenance["temperature"]}
    st = reqs[0]["state"]
    out["ask"] = {"noul": m0.ask(st, "Is the customer asking for a refund?"),
                  "choice": m0.ask(st, "Which team?", options=["billing", "tech", "sales"]),
                  "score": m0.ask(st, "How urgent?", levels=["low", "medium", "high"])}
    bad = {}
    man = json.load(open(Path(folder) / "manifest.json"))
    for what, patch in (("sha", {"sha256": "0" * 64}), ("size", {"bytes": man["files"]["output_block.pt"]["bytes"] + 1})):
        m2 = json.loads(json.dumps(man)); m2["files"]["output_block.pt"].update(patch)
        json.dump(m2, open(Path(folder) / "manifest.json", "w"))
        try:
            rob.Rwkv7OutputBlock(folder, device="cpu", tiny_ref_dir=tiny); bad[what] = "accepted"
        except OSError as e:
            bad[what] = "refused: " + str(e).replace(folder, "<folder>")
    json.dump(man, open(Path(folder) / "manifest.json", "w"))
    out["corrupt_manifest"] = bad
    print(json.dumps(out))
else:                                                  # the 2026-11-26 scorer, called as the run script calls the current one
    sys.path.insert(0, src)
    class Unsupported(ValueError): pass
    class Engine:
        name = "engine"; provenance = {}; latency = ""
        def __init__(self, **options): self.options = options
        def runtime(self): return {}
        def synchronize(self): pass
        def close(self): pass
    pkg, eng = types.ModuleType("decision_index"), types.ModuleType("decision_index.engines")
    eng.Engine, eng.Unsupported = Engine, Unsupported; pkg.engines = eng
    sys.modules["decision_index"], sys.modules["decision_index.engines"] = pkg, eng
    from j5head.di_engine import J5Engine
    import j5head
    assert Path(j5head.__file__).resolve().is_relative_to(Path(src).resolve()), j5head.__file__
    ro = json.load(open(Path(folder) / "readout.json"))
    reqs = json.load(open(req_path))
    out = {}
    for orders in ("given", "given,reverse"):
        e = J5Engine(model=ro["model"], revision=None, head=str(Path(folder) / "output_block.pt"), report=str(Path(folder) / "readout.json"),
                     device="cpu", orders=orders, tiny_ref_dir=tiny)
        out[orders] = {"answers": [e(state=r["state"], questions=r["questions"])[0]["answers"] for r in reqs]}
    e0 = J5Engine(model=ro["model"], revision=None, device="cpu", layout=ro["layout"], cue=ro["cue"], opt_rule=ro["opt_rule"], tiny_ref_dir=tiny)
    out["no_block"] = {"answers": [e0(state=r["state"], questions=r["questions"])[0]["answers"] for r in reqs]}
    print(json.dumps(out))
'''
REQUESTS = [
    {"state": {"ticket": "My card was charged twice for order 1832.", "plan": "pro", "history": ["refund requested 2 days ago"]},
     "questions": {"team": {"type": "choice", "instructions": "Which team should handle this?",
                            "criteria": {"billing": "payments and refunds", "tech": "bugs and outages", "sales": None}},
                   "refund": {"type": "noul", "instructions": "The customer is asking for a refund."},
                   "urgency": {"type": "score", "instructions": "How urgent is this?",
                               "criteria": ["not urgent", {"label": "soon", "description": "within a day"}, "immediately"]}}},
    {"state": "The thermostat reads 31 °C in the server room; two fans report zero RPM. " * 8,
     "questions": {"cause": {"type": "choice", "instructions": "Most likely cause?",
                             "criteria": {f"option {i}": None for i in range(12)}},
                   "page": {"type": "noul", "instructions": "Someone should be paged now.", "criteria": {"true": "page", "false": "wait"}}}},
    {"state": "用户说：订单 1832 被扣了两次款。", "questions": {"lang": {"type": "choice", "instructions": "What language is the state in?",
                                                                       "criteria": {"中文": None, "English": None, "日本語": None}}}},
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def walk_probs(ans: dict) -> list[float]:
    out = []
    for k in sorted(ans):
        a = ans[k]
        if a["type"] == "noul":
            out.append(float(a["noul"]))
        else:
            out += [float(v) for v in a["probabilities"].values()]
    return out


def recompute(rel: Path, features: Path, expected: dict) -> dict:
    sys.path.insert(0, str(rel / "src"))
    import numpy as np
    import j5head
    assert Path(j5head.__file__).resolve().is_relative_to(rel.resolve()), j5head.__file__
    from j5head.cache import Cache
    from j5head.evalkit import adjust, category_table, predict, probabilities, report
    from j5head.predict import load_head
    ro = json.load(open(rel / "readout.json"))
    head, ck = load_head(rel / "output_block.pt", "cpu")
    assert sum(p.numel() for p in head.parameters()) == ro["block"]["trained_parameters"]
    res = {}
    for split in ("gate", "long"):
        t0 = time.time()
        cache = Cache(features / split, load_opts=True, final_taps=ck["taps"], opt_taps=ck["opt_taps"])
        metas = cache.meta
        Zs, G, M = predict(None, cache, False, "cpu")
        Zh, _, _ = predict(head, cache, True, "cpu", bs=256, max_cells=8192)
        Zf = adjust(Zh, Zs, metas, ro["shrink"], ro["stock_buckets"])
        rs, rf = report(Zs, G, M, metas), report(Zf, G, M, metas, ro["temperature"])
        cf = category_table(probabilities(Zf, M, metas, ro["temperature"]), G, M, metas)
        cs = category_table(probabilities(Zs, M, metas), G, M, metas)
        ex = expected["splits"][split]
        ex_tasks = {r["task"]: r for r in expected["tasks"][split]}
        d = {"questions": len(cache), "seconds": round(time.time() - t0, 1),
             "untrained": {"accuracy_over_tasks": rs["macro"]["acc"], "accuracy": rs["all"]["acc"], "nll": rs["all"]["nll"], "ece": rs["all"]["ece"]},
             "block": {"accuracy_over_tasks": rf["macro"]["acc"], "accuracy": rf["all"]["acc"], "nll": rf["all"]["nll"], "ece": rf["all"]["ece"], "tasks_counted": rf["macro"]["categories"]},
             "expected": {"untrained": {k: ex["untrained"][k] for k in ("accuracy_over_tasks", "accuracy", "nll", "ece")},
                          "block": {k: ex["block"][k] for k in ("accuracy_over_tasks", "accuracy", "nll", "ece")}}}
        diffs = {"untrained_accuracy_over_tasks": abs(rs["macro"]["acc"] - ex["untrained"]["accuracy_over_tasks"]),
                 "untrained_nll": abs(rs["all"]["nll"] - ex["untrained"]["nll"]),
                 "block_accuracy_over_tasks": abs(rf["macro"]["acc"] - ex["block"]["accuracy_over_tasks"]),
                 "block_accuracy": abs(rf["all"]["acc"] - ex["block"]["accuracy"]),
                 "block_nll": abs(rf["all"]["nll"] - ex["block"]["nll"]), "block_ece": abs(rf["all"]["ece"] - ex["block"]["ece"]),
                 "per_task_block_max": max(abs(cf[t]["acc"] - ex_tasks[t]["block"]) for t in ex_tasks),
                 "per_task_untrained_max": max(abs(cs[t]["acc"] - ex_tasks[t]["untrained"]) for t in ex_tasks)}
        d["abs_differences"] = diffs
        d["tolerances"] = {"untrained_*": 1e-6, "block_accuracy_over_tasks": 5e-4, "block_accuracy": 5e-4, "block_nll": 2e-3, "block_ece": 3e-3, "per_task_block_max": 0.01}
        d["pass"] = (diffs["untrained_accuracy_over_tasks"] < 1e-6 and diffs["untrained_nll"] < 1e-5 and diffs["per_task_untrained_max"] < 1e-6
                     and diffs["block_accuracy_over_tasks"] < 5e-4 and diffs["block_accuracy"] < 5e-4 and diffs["block_nll"] < 2e-3
                     and diffs["block_ece"] < 3e-3 and diffs["per_task_block_max"] < 0.01 and set(cf) == set(ex_tasks)
                     and rf["macro"]["categories"] == ex["block"]["tasks_counted"] if "tasks_counted" in ex["block"] else True)
        res[split] = d
    return res


def tiny_checks(rel: Path, old_src: Path, tiny_ref: Path, scripts_j5: Path) -> dict:
    """A copy of the release folder with a random tiny block of the same kind, then the run script (shipped scorer)
    and the 2026-11-26 scorer on the same requests."""
    sys.path.insert(0, str(rel / "src"))
    import torch
    from j5head.heads import OutputBlock
    tmp = Path(tempfile.mkdtemp(prefix="ob-check-"))
    try:
        folder = tmp / "release"
        shutil.copytree(rel, folder, ignore=shutil.ignore_patterns("output_block.pt", "validation", "__pycache__"))
        torch.manual_seed(1)
        head = OutputBlock(hidden=64, n_taps_final=4, n_taps_opt=2, d=32, n_codes=255, mode="set", depth=2, dropout=0.1, tap_mix="mix", code_emb=False, residual=True)
        with torch.no_grad():
            for p in head.parameters():
                p.normal_(0, 0.3)
        ro = json.load(open(rel / "readout.json"))
        ck = {"state_dict": head.state_dict(), "head": head.cfg, "mode": "set", "hidden": 64, "taps": [1, 2, 3, 4], "opt_taps": [3, 4], "layout": ro["layout"],
              "cue": ro["cue"], "opt_rule": ro["opt_rule"], "n_layers": 4, "model": ro["model"], "revision": "tiny-random"}
        torch.save(ck, folder / "output_block.pt")
        man = json.load(open(folder / "manifest.json"))
        man["files"]["output_block.pt"] = {"sha256": sha256(folder / "output_block.pt"), "bytes": (folder / "output_block.pt").stat().st_size}
        json.dump(man, open(folder / "manifest.json", "w"))
        worker = tmp / "worker.py"; worker.write_text(WORKER, encoding="utf-8")
        reqs = tmp / "requests.json"; json.dump(REQUESTS, open(reqs, "w"), ensure_ascii=False)
        env = {**os.environ, "PYTHONPATH": str(scripts_j5), "PYTHONDONTWRITEBYTECODE": "1"}
        outs = {}
        for mode, src in (("runscript", str(rel / "src")), ("old", str(old_src))):
            t0 = time.time()
            r = subprocess.run([sys.executable, str(worker), mode, src, str(tiny_ref), str(folder), str(reqs)], capture_output=True, text=True, env=env, cwd=str(tmp))
            if r.returncode != 0:
                raise SystemExit(f"{mode} worker failed:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
            outs[mode] = json.loads(r.stdout.strip().splitlines()[-1]); outs[mode]["seconds"] = round(time.time() - t0, 1)
        new, old = outs["runscript"], outs["old"]
        n_tiny = sum(p.numel() for p in head.parameters())
        parity = {}
        for key in ("given", "given,reverse", "no_block"):
            a = [walk_probs(x) for x in new[key]["answers"]]; b = [walk_probs(x) for x in old[key]["answers"]]
            assert [len(x) for x in a] == [len(x) for x in b]
            parity[key] = {"questions": sum(len(x) for x in REQUESTS_Q), "probabilities": sum(len(x) for x in a),
                           "largest_difference": max(abs(p - q) for x, y in zip(a, b) for p, q in zip(x, y))}
        same_structure = all(json.dumps([sorted(x) for x in new[k]["answers"]]) == json.dumps([sorted(x) for x in old[k]["answers"]]) for k in ("given", "given,reverse", "no_block"))
        sums_ok = all(abs(sum(v for v in a["probabilities"].values()) - 1) < 1e-4 for key in ("given", "given,reverse", "no_block")
                      for ans in new[key]["answers"] for a in ans.values() if a["type"] != "noul")
        two_orders_differ = max(abs(p - q) for x, y in zip([walk_probs(x) for x in new["given"]["answers"]], [walk_probs(x) for x in new["given,reverse"]["answers"]]) for p, q in zip(x, y))
        block_differs = max(abs(p - q) for x, y in zip([walk_probs(x) for x in new["given"]["answers"]], [walk_probs(x) for x in new["no_block"]["answers"]]) for p, q in zip(x, y))
        out = {"tiny_model": "4 layers x 64, random weights (loading.py tiny mode, seed 0); random block of the released kind (set, depth 2, width 32, "
                             f"{n_tiny:,} parameters) with the released readout.json (temperatures, shrink, buckets, rendering)",
               "requests": len(REQUESTS), "questions": sum(len(r["questions"]) for r in REQUESTS),
               "run_script": {"trained_parameters_in_provenance": new["given"]["trained_parameters"], "expected": n_tiny, "sha256_matches_file": new["given"]["sha256"] == man["files"]["output_block.pt"]["sha256"],
                              "orders_given": new["given"]["orders"], "orders_two": new["given,reverse"]["orders"], "name_block": new["given"]["name"], "name_no_block": new["no_block"]["name"],
                              "no_block_provenance_output_block": new["no_block"]["output_block"], "no_block_temperature": new["no_block"]["temperature"],
                              "rendering": {k: new["given"][k] for k in ("layout", "cue", "opt_rule")}, "ask": new["ask"], "corrupt_manifest": new["corrupt_manifest"],
                              "probabilities_sum_to_one": sums_ok, "two_orders_change_the_answer_by_up_to": two_orders_differ, "block_changes_the_answer_by_up_to": block_differs,
                              "seconds": new["seconds"]},
               "parity_old_vs_shipped_scorer": {"same_structure": same_structure, **parity, "seconds_old": old["seconds"]}}
        out["pass"] = (new["given"]["trained_parameters"] == n_tiny and out["run_script"]["sha256_matches_file"] and new["given"]["orders"] == ["given"]
                       and new["given,reverse"]["orders"] == ["given", "reverse"] and new["no_block"]["output_block"] is None and not new["no_block"]["temperature"]
                       and all(v.startswith("refused") for v in new["corrupt_manifest"].values()) and sums_ok and same_structure
                       and all(v["largest_difference"] < 1e-6 for v in parity.values()) and block_differs > 1e-3
                       and {k: new["given"][k] for k in ("layout", "cue", "opt_rule")} == {k: ro[k] for k in ("layout", "cue", "opt_rule")})
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


REQUESTS_Q = [r["questions"] for r in REQUESTS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=str(REL))
    ap.add_argument("--features", required=True, help="directory with the cached features: gate/ and long/")
    ap.add_argument("--old-src", required=True, help="src/ of the 2026-11-26 code bundle")
    ap.add_argument("--tiny-ref", required=True, help="directory with the rwkv7_ref/ package of the tiny test model")
    ap.add_argument("--scripts-j5", default=str(P / "scripts" / "j5"), help="where rwkv_tok.py lives (tiny mode tokenizer)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-recompute", action="store_true")
    a = ap.parse_args()
    rel = Path(a.release).resolve()
    a.features, a.old_src, a.tiny_ref, a.scripts_j5 = (str(Path(x).resolve()) for x in (a.features, a.old_src, a.tiny_ref, a.scripts_j5))
    T0 = time.time()
    man = json.load(open(rel / "manifest.json"))
    ro = json.load(open(rel / "readout.json"))
    hashes = {k: sha256(rel / k) for k in sorted(man["files"]) if k.endswith((".py", ".json", ".pt", ".txt")) and not k.startswith("validation/")}
    w = hashes["output_block.pt"]
    hash_check = {"weights_sha256": w, "equals_manifest": w == man["files"]["output_block.pt"]["sha256"] == man["block"]["sha256"],
                  "equals_readout": w == ro["block"]["sha256"], "bytes": (rel / "output_block.pt").stat().st_size, "bytes_equal_manifest": (rel / "output_block.pt").stat().st_size == man["files"]["output_block.pt"]["bytes"],
                  "every_listed_file_matches_manifest": all(sha256(rel / k) == v["sha256"] for k, v in man["files"].items())}
    hash_check["pass"] = all(v for k, v in hash_check.items() if isinstance(v, bool))
    expected = json.load(open(rel / "validation" / "heldout_results.json"))
    rec = None if a.skip_recompute else recompute(rel, Path(a.features), expected)
    tiny = tiny_checks(rel, Path(a.old_src), Path(a.tiny_ref), Path(a.scripts_j5))
    passed = hash_check["pass"] and tiny["pass"] and (rec is None or all(v["pass"] for v in rec.values()))
    out = {"what": "Checks made on the exact released folder before publication, on a Mac without a GPU; the 7.2B backbone was not loaded "
                   "(the held-out numbers were recomputed from the trial's cached hidden states; the run script was exercised on a tiny test model).",
           "date": time.strftime("%Y-%m-%d"), "python": sys.version.split()[0], "torch": __import__("torch").__version__,
           "hashes": hashes, "weights": hash_check,
           "recompute_from_cached_features": rec if rec is not None else "skipped",
           "tiny_model_run_script_and_parity": tiny, "seconds": round(time.time() - T0, 1), "passed": bool(passed)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"passed": out["passed"], "weights": hash_check["pass"], "recompute": None if rec is None else {k: (v["pass"], v["abs_differences"]) for k, v in rec.items()},
                      "tiny": tiny["pass"], "tiny_detail": {k: v for k, v in tiny.items() if k not in ("tiny_model",)}, "seconds": out["seconds"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
