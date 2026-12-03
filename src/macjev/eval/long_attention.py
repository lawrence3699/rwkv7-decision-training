"""Query-chunked SDPA for long inputs on MPS / CPU (2026-09-24, 25,600-token context).

PyTorch's SDPA on MPS (and its CPU math path whenever a mask is present) materialises the
[heads x queries x keys] score matrix: for Qwen3.5-0.8B (8 heads) at 25,600 tokens that is
~21 GB in fp32 per full-attention layer call, enough to freeze the 64 GB Mac. This attention
function splits the QUERIES into chunks of ``CHUNK`` (default 1024) and calls transformers' own
``sdpa_attention_forward`` per chunk with the exact mask slice (a causal mask is built when
transformers skipped it), so peak attention memory is ~heads x CHUNK x keys (0.84 GB fp32 at
25.6K) and the result is the same computation: softmax rows are independent per query.

Inputs of at most ``CHUNK`` queries go straight to ``sdpa_attention_forward`` unchanged, so short
rows are bit-identical to the plain "sdpa" implementation. CUDA keeps plain sdpa (flash /
memory-efficient kernels already avoid the score matrix).

    from macjev.eval.long_attention import enable
    enable(model)            # model.set_attn_implementation("macjev_chunked_sdpa")
"""
from __future__ import annotations

import torch

NAME = "macjev_chunked_sdpa"
CHUNK = 1024
_REGISTERED = False
STATS = {"chunked_calls": 0}          # how often the chunked path ran (tests, diagnostics)


def chunked_sdpa_forward(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                         attention_mask: torch.Tensor | None, dropout: float = 0.0, scaling: float | None = None,
                         is_causal: bool | None = None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    q_len, kv_len = query.shape[2], key.shape[2]
    chunk = int(getattr(module, "macjev_attn_chunk", CHUNK) or CHUNK)
    if q_len <= chunk:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, **kwargs)
    STATS["chunked_calls"] += 1
    causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    past = kv_len - q_len                                      # queries are the last q_len positions
    outs = []
    for s in range(0, q_len, chunk):
        e = min(q_len, s + chunk)
        if attention_mask is not None:
            m = attention_mask if attention_mask.shape[-2] == 1 else attention_mask[:, :, s:e, :]
        elif causal:
            qpos = torch.arange(s + past, e + past, device=query.device)
            kpos = torch.arange(kv_len, device=query.device)
            m = (kpos[None, :] <= qpos[:, None])[None, None]    # bool [1, 1, chunk, kv]: True = attend
        else:
            m = None
        out, _ = sdpa_attention_forward(module, query[:, :, s:e], key, value, m, dropout=dropout, scaling=scaling,
                                        is_causal=False, **kwargs)
        outs.append(out)
    return torch.cat(outs, dim=1), None                          # [B, q_len, heads, head_dim] like sdpa


def register() -> str:
    global _REGISTERED
    if not _REGISTERED:
        from transformers import AttentionInterface
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
        AttentionInterface.register(NAME, chunked_sdpa_forward)
        AttentionMaskInterface.register(NAME, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])   # same masks as sdpa
        _REGISTERED = True
    return NAME


def enable(model, chunk: int = CHUNK) -> str | None:
    """Switch ``model`` (loaded with sdpa) to the chunked implementation; returns the name, or None when the
    model is not on sdpa (e.g. eager / flash-attention-2 were requested explicitly) and is left unchanged."""
    current = getattr(model.config, "_attn_implementation", None)
    if current not in ("sdpa", NAME):
        return None
    model.set_attn_implementation(register())
    for m in model.modules():
        if hasattr(m, "is_causal"):
            m.macjev_attn_chunk = int(chunk)
    return NAME
