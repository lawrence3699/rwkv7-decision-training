"""Prepare a fine-tuned RWKV-7 model directory (official Transformers layout: `rwkv7.blocks.N.att.*`, `head.weight`)
for llama.cpp's stock `convert_hf_to_gguf.py`: the same tensors under the names its RWKV-7 converter maps
(`model.layers.N.attention.*`, ...), the config, and the RWKV World vocabulary file it reads. No value is changed;
tensors keep their dtype.

    python gguf_prepare.py --model <model dir> --vocab rwkv_vocab_v20230424.txt --out <dir>
    python <llama.cpp>/convert_hf_to_gguf.py <dir> --outtype f16 --outfile model-F16.gguf
"""
import argparse, json, re, shutil
from pathlib import Path


def gguf_name(k: str) -> str:
    if k == "head.weight":
        return k
    if not k.startswith("rwkv7."):
        raise ValueError(f"unexpected tensor name {k}")
    k = "model." + k[len("rwkv7."):]
    k = k.replace("model.emb.", "model.embeddings.")
    k = re.sub(r"^model\.blocks\.(\d+)\.", r"model.layers.\1.", k)
    k = k.replace("model.layers.0.ln0.", "model.layers.0.pre_norm.")
    k = k.replace(".att.", ".attention.").replace(".ffn.", ".feed_forward.")
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--vocab", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, out = Path(a.model), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    with safe_open(str(src / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            tensors[gguf_name(k)] = f.get_tensor(k)
    if len(set(tensors)) != len(tensors):
        raise SystemExit("two tensors got the same name")
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(src / "config.json"))
    cfg.pop("auto_map", None)                    # the converter reads the numbers only; no remote code is involved
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    shutil.copyfile(a.vocab, out / "rwkv_vocab_v20230424.txt")
    print(json.dumps({"tensors": len(tensors), "layers": cfg.get("num_hidden_layers"), "hidden_size": cfg.get("hidden_size"), "out": str(out)}))


if __name__ == "__main__":
    main()
