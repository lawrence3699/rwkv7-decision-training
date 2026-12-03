"""The GGUF chain on a tiny random RWKV-7 model, float32: PyTorch (the evaluated Predictor) against rwkv7-score.

    gguf_tiny_check.py make  <official model code dir> <out dir>      tiny model in the official layout (+ manifest, readout)
    gguf_tiny_check.py check <out dir> <tiny.gguf> <rwkv7-score> <vocab file> <fixtures.jsonl> [n]

`official model code dir` holds modeling_rwkv7.py / configuration_rwkv7.py (the base model's snapshot). The tiny model
has head_dim 64 like the real one (llama.cpp's RWKV-7 group norm uses the constant 64e-5 = head_dim x norm_eps).
PYTHONPATH must hold the scorer modules (src/) for `check`.
"""
import os
import importlib, json, shutil, sys
from pathlib import Path

CFG = dict(vocab_size=65536, hidden_size=128, num_hidden_layers=3, head_dim=64, num_heads=2,
           decay_low_rank_dim=8, a_low_rank_dim=8, v_low_rank_dim=8, gate_low_rank_dim=16)


def official(out: Path):
    sys.path.insert(0, str(out / "ref"))
    return (importlib.import_module("rwkv7_ref.modeling_rwkv7"), importlib.import_module("rwkv7_ref.configuration_rwkv7").Rwkv7Config)


if sys.argv[1] == "make":
    import torch
    from safetensors.torch import save_file
    code, out = Path(sys.argv[2]), Path(sys.argv[3])
    ref = out / "ref" / "rwkv7_ref"; ref.mkdir(parents=True, exist_ok=True)
    for f in code.glob("*.py"):
        shutil.copyfile(f, ref / f.name)
    (ref / "__init__.py").write_text("")
    M, C = official(out)
    cfg = C(**CFG)
    torch.manual_seed(7)
    net = M.Rwkv7ForCausalLM(cfg).float()
    with torch.no_grad():
        for p in net.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.05)                  # zero-initialised parts would make the comparison vacuous
            elif p.dim() == 2 and p.shape[0] == 65536:
                p.normal_(0, 0.4)                   # embeddings / head: spread-out logits make it sharp
    m = out / "model"; m.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(m / "model.safetensors"), metadata={"format": "pt"})
    d = cfg.to_dict(); d["architectures"] = ["Rwkv7ForCausalLM"]
    json.dump(d, open(m / "config.json", "w"), indent=2, default=str)
    json.dump({"base": "tiny-random", "base_revision": None, "run": "tiny", "which": "raw", "steps": 0, "layout": "auto", "cue": "paren",
               "opt_rule": "v3", "dtype": "float32", "weights_sha256": "tiny"}, open(m / "ft_manifest.json", "w"))
    json.dump({"layout": "auto", "cue": "paren", "opt_rule": "v3", "orders": "given,reverse",
               "temperature": {"choice": {"a": -0.2, "b": 0.0, "form": "single"}, "noul": {"a": -0.3, "b": 0.0, "form": "single"},
                               "score": {"a": -0.3, "b": 0.0, "form": "single"}}}, open(m / "jev_readout.json", "w"))
    print("tiny model:", m, "| tensors", len(net.state_dict()), "| head_dim", cfg.head_dim, "| norm_eps", cfg.norm_eps)
else:
    import torch
    from safetensors.torch import load_file
    out, gguf, binary, vocab, fixtures = sys.argv[2:7]
    n = int(sys.argv[7]) if len(sys.argv) > 7 else 40
    out = Path(out); tiny = out / "model"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rwkv7_decision_gguf import Rwkv7DecisionGGUF, RwkvWorldTokenizer
    shutil.copyfile(vocab, tiny / "rwkv_vocab_v20230424.txt")
    import os
    ngl = int(os.environ.get("TINY_NGL", "0"))            # 0 + CUDA_VISIBLE_DEVICES="" = float32 on the CPU, the exact comparison
    g = Rwkv7DecisionGGUF(gguf, binary=binary, model_dir=tiny, ngl=ngl, threads=4)
    from j5head.layout import CTX_LIMIT                     # after the GGUF runtime put the scorer modules on the path
    from j5head.predict import Predictor
    M, C = official(out)
    net = M.Rwkv7ForCausalLM(C(**CFG)).float()
    net.load_state_dict(load_file(str(tiny / "model.safetensors")))
    rd = json.load(open(tiny / "jev_readout.json"))
    ref = Predictor(net.eval(), RwkvWorldTokenizer(vocab).encode, head=None, report=str(tiny / "jev_readout.json"), layout=rd["layout"],
                    cue=rd["cue"], orders=("given", "reverse"), max_tokens=CTX_LIMIT, max_ans_tokens=8000, opt_rule=rd["opt_rule"])
    reqs = [json.loads(l) for l in open(fixtures, encoding="utf-8")][:n]
    worst, flips, nq, tokens = 0.0, 0, 0, 0
    try:
        for r in reqs:
            body = [{"state": r["state"], "questions": [{k: q[k] for k in ("ins", "options", "qtype")} for q in r["questions"]]}]
            a, b = ref(body)[0], g.engine.pred(body)[0]
            tokens += ref.last_info[0]["n_tokens"]
            assert ref.last_info[0]["n_tokens"] == g.engine.pred.last_info[0]["n_tokens"], "the two paths rendered different token counts"
            for pa, pb in zip(a, b):
                worst = max(worst, max(abs(x - y) for x, y in zip(pa, pb))); nq += 1
                flips += max(range(len(pa)), key=pa.__getitem__) != max(range(len(pb)), key=pb.__getitem__)
    finally:
        g.close()
    ok = worst <= 1e-4
    print(json.dumps({"tiny_check": "PASS" if ok else "FAIL", "ngl": ngl, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "gpu_offload": g.server.info.get("gpu_offload"), "requests": len(reqs), "questions": nq, "tokens": tokens,
                      "largest_probability_difference": worst, "different_top_answers": flips, "llama": g.server.info.get("desc")}))
    sys.exit(0 if ok else 1)
