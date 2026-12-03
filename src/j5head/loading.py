"""Load the frozen backbone and its tokenizer: `(model, encode)`.

The real model is the official Transformers-format repo (remote code, bf16). `tiny_ref_dir` instead builds a tiny
random-weight RWKV-7 from a local copy of that modeling code (package `rwkv7_ref/` inside the given directory):
CPU smoke tests only, never a real model on the Mac.
`model` may also be a local directory: a fine-tuned model exported by j5ft.export (same files as the official repo).
With `tiny_ref_dir`, such a directory supplies the weights of the tiny model.
"""
from __future__ import annotations
import importlib, json, re, sys
from pathlib import Path

import torch

from .codes import build_codes, code_token_ids

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "RWKV/RWKV7-G1l-7.2B-20261031"


def resolve_revision(model: str, revision: str | None) -> str:
    """The exact commit of the model repo. The repo ships code that is executed (trust_remote_code) and its weights
    or tokenizer could be replaced under the same name, so a run never loads "whatever is there today":
    pass a commit hash, or `latest` / a branch name to look the hash up once; it is then stored with the run."""
    if Path(model).is_dir():                            # an exported fine-tune: its manifest names the base commit
        return local_revision(model)
    if not revision:
        raise SystemExit("--revision is required: a commit hash of the model repo, or 'latest' to pin the current one")
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    from huggingface_hub import HfApi
    return HfApi().model_info(model, revision=None if revision == "latest" else revision).sha


def local_revision(model_dir: str) -> str:
    """What identifies a local model directory in caches and reports: `local:` + the sha256 of its weights as
    recorded by j5ft.export (first 16 hex digits), or `local` for a directory without that manifest."""
    man = Path(model_dir) / "ft_manifest.json"
    if man.exists():
        return "local:" + str(json.load(open(man)).get("weights_sha256", ""))[:16]
    return "local"


def _local_weights(model_dir: str) -> dict:
    from safetensors.torch import load_file
    return load_file(str(Path(model_dir) / "model.safetensors"))


def load_backbone(model: str = DEFAULT_MODEL, revision: str | None = None, device: str = "cuda",
                  tiny_ref_dir: str | None = None):
    local = Path(model).is_dir()
    if tiny_ref_dir:
        sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, tiny_ref_dir)
        ref = importlib.import_module("rwkv7_ref.modeling_rwkv7")
        cfg = importlib.import_module("rwkv7_ref.configuration_rwkv7").Rwkv7Config(
            vocab_size=65536, hidden_size=64, num_hidden_layers=4, head_dim=16, num_heads=4,
            decay_low_rank_dim=8, a_low_rank_dim=8, v_low_rank_dim=8, gate_low_rank_dim=8)
        torch.manual_seed(0)
        net = ref.Rwkv7ForCausalLM(cfg).float()
        with torch.no_grad():                           # zero-initialised parts would make every test vacuous
            for p in net.parameters():
                if p.abs().sum() == 0:
                    p.normal_(0, 0.05)
        if local:                                       # a tiny fine-tune exported by the smoke test
            net.load_state_dict({k: v.float() for k, v in _local_weights(model).items()})
        from rwkv_tok import RwkvWorldTokenizer
        return net.eval(), RwkvWorldTokenizer().encode
    from transformers import AutoModelForCausalLM, AutoTokenizer
    revision = None if local else resolve_revision(model, revision)
    tok = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=True)
    kw = dict(revision=revision, trust_remote_code=True, dtype=torch.bfloat16)
    try:                                                # straight onto the card: no 14 GB copy in host memory
        net = AutoModelForCausalLM.from_pretrained(model, device_map={"": device}, **kw)
    except (ImportError, ValueError, TypeError, NotImplementedError):
        net = AutoModelForCausalLM.from_pretrained(model, **kw).to(device)
    return net.eval(), lambda s: tok.encode(s, add_special_tokens=False)


def frozen_codes(encode) -> tuple[list[str], list[int]]:
    """The option codes the corpus was built with; refuses a tokenizer that does not reproduce them."""
    frozen = json.load(open(Path(__file__).with_name("option_codes.json")))
    codes = build_codes(encode)
    if codes != frozen["codes"] or code_token_ids(encode, codes) != frozen["token_ids_with_space"]:
        raise SystemExit("option codes differ from src/j5head/option_codes.json: the tokenizer is not the one the corpus assumed")
    return frozen["codes"], frozen["token_ids_with_space"]


def scale_taps(taps: list[int], n_layers: int, ref_layers: int = 32) -> list[int]:
    """Tap indices are written for the 32-layer 7.2B model; a tiny test model gets the same relative depths."""
    return taps if n_layers == ref_layers else sorted({max(1, round(t * n_layers / ref_layers)) for t in taps})
