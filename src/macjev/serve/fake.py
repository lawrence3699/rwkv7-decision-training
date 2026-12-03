"""Fake engine for UI / demo development: no model is loaded.

``FakeEngine`` has the same ``decide_many(state, questions, category=None)`` surface and result
keys as ``macjev.runtime.engine.DecisionEngine``. Questions are rendered with the real
``macjev.render.Renderer`` (so token counts and ``InputBudgetError`` behave like the real server);
logits are deterministic pseudo-random numbers from a SHA-256 of (serialised state, question,
option name). Latency is simulated from token counts (``latency_scale`` 0 = no sleeping).

Tokenizer (``tokenizer=``): ``"auto"`` = the Qwen3.5-0.8B-Base tokenizer files under
``models/bases`` when present (tokenizer only, never the weights), else ``"approx"`` - a small
deterministic regex tokenizer (~4 characters per token for Latin text, one token per CJK
character) that satisfies the renderer's single-token readout checks.
"""
from __future__ import annotations

import os
import hashlib
import json
import math
import re
import time
import zlib
from typing import Any, Sequence

from ..render import CONTEXT_LIMIT, HARD_HEAD_MAX, Renderer, serialize_state
from ..schema import option_names

FAKE_MODEL_ID = "macjev-fake"

_CJK = "⺀-鿿가-힯豈-﫿＀-￯"
_APPROX_RE = re.compile(rf"[{_CJK}]|\s?[^\W{_CJK}]{{1,4}}|\s?[^\w\s{_CJK}]{{1,3}}|\s+", re.UNICODE)


class ApproxTokenizer:
    """Deterministic stand-in with the ``tok(text, add_special_tokens=..., split_special_tokens=...)`` API."""
    name = "approx"
    vocab = 151_000

    def __call__(self, text: str, add_special_tokens: bool = False, split_special_tokens: bool = True, **_: Any):
        ids = [zlib.crc32(p.encode("utf-8")) % self.vocab for p in _APPROX_RE.findall(text)]
        return {"input_ids": ids}


def load_tokenizer(kind: str = "auto"):
    """``"approx"`` | ``"auto"`` | a path to a Hugging Face tokenizer directory."""
    if kind == "approx":
        return ApproxTokenizer()
    if kind == "auto":
        try:
            from ..assemble import load_tokenizer as _load
            from ..paths import QWEN_08B_BASE
            return _load(QWEN_08B_BASE)
        except Exception:               # no local tokenizer files / transformers missing
            return ApproxTokenizer()
    import os
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(kind))


def _unit(*parts: str) -> float:
    h = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


class FakeBackend:
    """Mirrors the backend attributes the adapter reads (``renderer``, ``name``)."""
    name = "fake"

    def __init__(self, tokenizer, max_len: int, head_max: int):
        self.renderer = Renderer(tokenizer, "verdict", max_len=max_len, head_max=head_max)


class FakeEngine:
    label = FAKE_MODEL_ID
    backend_name = "fake"
    backend_note = ""
    acceptance_status = "fake"
    runtime_category = "typed_official"
    readout = "verdict"

    def __init__(self, tokenizer: Any = "auto", max_len: int = CONTEXT_LIMIT, head_max: int = HARD_HEAD_MAX,
                 latency_scale: float = 1.0):
        tok = load_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
        self.tokenizer_name = getattr(tok, "name", None) or getattr(tok, "name_or_path", type(tok).__name__)
        self.max_len, self.head_max = max_len, head_max
        self.backend = FakeBackend(tok, max_len, head_max)
        self.latency_scale = float(latency_scale)
        self.config = {"format": "fake", "model_name": FAKE_MODEL_ID}

    def _logits(self, state_text: str, q: dict) -> list[float]:
        qtext = json.dumps({"t": q["t"], "ins": q["ins"], "crit": q.get("crit")}, ensure_ascii=False, sort_keys=True,
                           default=str)
        # spread in [-2, 2]; one option per question gets a boost so answers are not all flat
        names = option_names(q)
        z = [4.0 * _unit(state_text, qtext, n) - 2.0 for n in names]
        z[int(_unit(state_text, qtext, "#winner") * len(names))] += 1.5
        return z

    def decide_many(self, state: Any, questions: Sequence[dict], category: str | None = None) -> list[dict]:
        if not questions:
            return []
        t0 = time.monotonic()
        r = self.backend.renderer
        rendered = [r.render(state, q) for q in questions]        # raises InputBudgetError like the real engine
        n_prefix = rendered[0].prefix_len
        n_suffix = [len(x.ids) - x.prefix_len for x in rendered]
        scale = self.latency_scale if self.latency_scale > 0 else 1.0     # reported even when not slept
        prefix_ms = (2.0 + 0.02 * n_prefix) * scale
        q_ms = [(1.0 + 0.05 * n) * scale for n in n_suffix]
        if self.latency_scale > 0:
            time.sleep((prefix_ms + sum(q_ms)) / 1000.0)
        total_ms = (time.monotonic() - t0) * 1000
        state_text = serialize_state(state)
        out = []
        for q, n_suf, ms in zip(questions, n_suffix, q_ms):
            names = option_names(q)
            z = self._logits(state_text, q)
            m = max(z)
            e = [math.exp(v - m) for v in z]
            s = sum(e)
            p = [v / s for v in e]
            i = max(range(len(p)), key=p.__getitem__)
            timing = {"prefix_ms": prefix_ms, "total_ms": total_ms, "prefix_reused": False,   # no cache: every state is "read"
                      "n_prefix": n_prefix, "batch_total_ms": total_ms}
            out.append({"answer": names[i], "probabilities": dict(zip(names, p)), "top_probability": p[i],
                        "input_tokens": n_prefix + n_suf, "latency_ms": prefix_ms + ms if len(questions) == 1 else ms,
                        "model": self.label, "acceptance_status": self.acceptance_status, "temperature": 1.0,
                        "logits": z, "backend": self.backend_name, "backend_note": "", "timing": timing})
        return out
