"""Maps systemone-compatible requests onto ``DecisionEngine.decide_many`` (or the fake engine).

One request = one state, so all of its questions go to ONE ``decide_many`` call: the state
prefix is read once and every question is scored on a copy of it.

Budgets are checked with the engine's own renderer BEFORE the model runs, per question, so the
422 names the question at fault. Nothing is ever truncated:

* question + options + readout ("head") > ``head_max`` (2,048 = ``render.HARD_HEAD_MAX``) -> 422
* state + head > ``max_len`` (25,600 = ``render.CONTEXT_LIMIT`` for current releases) -> 422
  (code ``input_budget_exceeded`` for both).

Answer arithmetic (all over the engine's calibrated, renormalised probabilities):

* noul:   ``noul`` = p(true)
* choice: ``choice`` = argmax option, ``probabilities`` = {option: p}, ``confidence``
* score:  ``score`` = sum_i i * p_i over level indices 0..K-1, ``legend`` = {"0": label, ...},
          ``probabilities`` = {"0": p_0, ...}, ``confidence``
* ``timing.prefix_cached`` (present only when True) means the state was identical to the previous request's and the
  backend reused it (``prefix_ms`` is then 0: nothing was read).
* confidence = (k * p_max - 1) / (k - 1) for k options, clipped to [0, 1]; 1.0 when k == 1.
  It is 0 for a uniform distribution and 1 when one option has all the mass.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from ..render import CONTEXT_LIMIT, HARD_HEAD_MAX, InputBudgetError
from .schema import ApiError, ParsedRequest, QuestionSpec, parse_request

REAL_MODEL_ID = "jev-style-0.8b-decision-v3"
DEV_MODEL_ID = "jev-style-0.8b-dev-untrained"   # an untrained dev release must never pass for the real model
DEFAULT_CATEGORY = "typed_official"      # calibration family for API questions (typed decisions)

_HEAD_RE = re.compile(r"need (\d+) tokens; head budget=(\d+)")
_TOTAL_RE = re.compile(r"input needs (\d+) tokens; max_len=(\d+)")


def confidence(probs: list[float]) -> float:
    k = len(probs)
    if k <= 1:
        return 1.0
    return float(min(1.0, max(0.0, (k * max(probs) - 1.0) / (k - 1.0))))


def renormalise(probs: list[float]) -> list[float]:
    clean = [float(p) if math.isfinite(p) and p > 0 else 0.0 for p in probs]
    s = sum(clean)
    if s <= 0:
        return [1.0 / len(clean)] * len(clean)
    return [p / s for p in clean]


def _budget_error(err: Exception, qid: str | None) -> ApiError:
    msg = str(err)
    m = _HEAD_RE.search(msg)
    if m:
        return ApiError(422, "input_budget_exceeded",
                        f"question/options need {m.group(1)} tokens; the limit is {m.group(2)} (nothing truncated)",
                        qid, kind="head", tokens=int(m.group(1)), limit=int(m.group(2)))
    m = _TOTAL_RE.search(msg)
    if m:
        return ApiError(422, "input_budget_exceeded",
                        f"state + question need {m.group(1)} tokens; the limit is {m.group(2)} (nothing truncated)",
                        qid, kind="total", tokens=int(m.group(1)), limit=int(m.group(2)))
    return ApiError(422, "input_budget_exceeded", msg, qid)


class EngineAdapter:
    """Thread-safe wrapper: one engine call at a time (never two heavy model jobs at once)."""

    def __init__(self, engine: Any, model_id: str | None = None, category: str = DEFAULT_CATEGORY,
                 head_max: int = HARD_HEAD_MAX, release_sha: str | None = None):
        self.engine = engine
        self.model_id = model_id or getattr(engine, "label", REAL_MODEL_ID)
        self.category = category
        self.renderer = engine.backend.renderer
        if head_max > HARD_HEAD_MAX:
            raise ValueError(f"head_max may not exceed {HARD_HEAD_MAX}")
        self.head_notes: list[str] = []
        if self.renderer.head_max != head_max:
            # DecisionEngine.decide_many renders with the backend renderer's head_max (the release's
            # budgets.head_max, 1,024 by default); the model is trained with heads up to 2,048
            # (train uses render.HARD_HEAD_MAX), and the API promises 2,048, so the server sets it.
            self.head_notes.append(f"head_max raised from release {self.renderer.head_max} to {head_max}")
            self.renderer.head_max = head_max
        self.head_max = head_max
        self.max_len = int(self.renderer.max_len)
        self.release_sha = release_sha
        self._lock = threading.Lock()

    @property
    def backend(self) -> str:
        return getattr(self.engine, "backend_name", "unknown")

    # -- budget -------------------------------------------------------------------------
    def check_budget(self, parsed: ParsedRequest) -> dict:
        """Render every question against the state with the engine's renderer; raise ApiError 422 on
        the first question that does not fit. Returns token counts {prefix, heads: {id: n}}."""
        r = self.renderer
        prefix = r.prefix_ids(parsed.state)                 # state tokenised once
        heads = {}
        for q in parsed.questions:
            pieces = dict(r.pieces("", q.internal), prefix=prefix)
            try:
                rend = r.assemble(pieces)
            except InputBudgetError as e:
                raise _budget_error(e, q.id) from None
            heads[q.id] = rend.header_tokens
        return {"prefix": len(prefix), "heads": heads}

    # -- main entry -----------------------------------------------------------------------
    def systemone(self, body: Any) -> dict:
        t0 = time.perf_counter()
        parsed = body if isinstance(body, ParsedRequest) else parse_request(body)
        with self._lock:
            counts = self.check_budget(parsed)
            try:
                results = self.engine.decide_many(parsed.state, [q.internal for q in parsed.questions],
                                                  category=self.category)
            except InputBudgetError as e:           # the pre-check should make this unreachable
                raise _budget_error(e, None) from None
        answers, q_ms = {}, {}
        prefix_ms = float(results[0].get("timing", {}).get("prefix_ms", 0.0)) if results else 0.0
        # the backends keep the most recent state; an identical state in the next request is not re-read
        prefix_cached = bool(results[0].get("timing", {}).get("prefix_reused")) if results else False
        for q, res in zip(parsed.questions, results):
            answers[q.id] = self._answer(q, res)
            lat = float(res.get("latency_ms", 0.0))
            q_ms[q.id] = round(max(0.0, lat - prefix_ms) if len(results) == 1 else lat, 3)
        n_prefix = counts["prefix"]
        input_tokens = n_prefix + sum(counts["heads"].values())
        return {"model": self.model_id, "answers": answers,
                "usage": {"input_tokens": int(input_tokens), "output_tokens": 0},
                "timing": {"total_ms": round((time.perf_counter() - t0) * 1000, 3), "prefix_ms": round(prefix_ms, 3),
                           "question_ms": q_ms, **({"prefix_cached": True} if prefix_cached else {})},
                "backend": self.backend}

    @staticmethod
    def _answer(q: QuestionSpec, res: dict) -> dict:
        probs_by_name = res["probabilities"]
        names = list(probs_by_name)                  # canonical option order from the engine
        if q.type == "choice":
            names = q.options
        p = renormalise([float(probs_by_name[n]) for n in names])
        if q.type == "noul":
            return {"type": "noul", "noul": p[names.index("true")]}
        i = max(range(len(p)), key=p.__getitem__)
        if q.type == "choice":
            return {"type": "choice", "choice": names[i], "probabilities": dict(zip(names, p)),
                    "confidence": confidence(p)}
        return {"type": "score", "score": float(sum(k * v for k, v in enumerate(p))), "legend": dict(q.legend),
                "probabilities": dict(zip(q.options, p)), "confidence": confidence(p)}

    # -- /v1/models -------------------------------------------------------------------------
    def models(self) -> dict:
        entry = {"id": self.model_id, "context_tokens": self.max_len, "head_max_tokens": self.head_max,
                 "backend": self.backend, "release_sha": self.release_sha}
        entry.update(self.release_info())
        note = "; ".join(filter(None, [getattr(self.engine, "backend_note", ""), *self.head_notes]))
        if note:
            entry["note"] = note
        return {"object": "list", "data": [entry],
                # the shape the public systemone SDKs read from GET /v1/models
                "models": [{"name": self.model_id, "release_date": self._release_date(),
                            "description": "Jev-Style 0.8B Decision v3 local typed-decision model (noul / choice / score)"
                            if self.model_id != "macjev-fake" else "Fake engine (deterministic, no model)"}]}

    def release_info(self) -> dict:
        """Release labelling taken from release_config.json (``untrained`` is True for a dev release)."""
        cfg = getattr(self.engine, "config", {}) or {}
        kind = str(cfg.get("release_kind") or ("fake" if self.model_id == "macjev-fake" else "release"))
        return {"model_name": cfg.get("model_name") or self.model_id, "release_kind": kind,
                "untrained": is_untrained(cfg), "acceptance_status": cfg.get("acceptance_status")
                or getattr(self.engine, "acceptance_status", None)}

    def _release_date(self) -> str:
        cfg = getattr(self.engine, "config", {}) or {}
        return str(cfg.get("release_date") or cfg.get("created") or "")


def release_fingerprint(release: str | Path) -> str | None:
    """sha256 of release_config.json (it pins the sha256 of every weight file)."""
    p = Path(release) / "release_config.json"
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def is_untrained(cfg: dict) -> bool:
    return bool(cfg.get("untrained")) or str(cfg.get("release_kind", "")).startswith("dev")


def build_real_adapter(release: str | Path, backend: str | None = None, category: str = DEFAULT_CATEGORY,
                       head_max: int = HARD_HEAD_MAX) -> EngineAdapter:
    """Loads the real model. Only call from processes that are allowed to (one heavy job at a time)."""
    from ..runtime.engine import DecisionEngine
    engine = DecisionEngine(release, backend=backend)
    if engine.max_len > CONTEXT_LIMIT:
        raise ValueError("release max_len exceeds the context limit")
    model_id = DEV_MODEL_ID if is_untrained(getattr(engine, "config", {}) or {}) else REAL_MODEL_ID
    return EngineAdapter(engine, model_id, category, head_max, release_fingerprint(release))


def build_fake_adapter(tokenizer: Any = "auto", latency_scale: float = 1.0, head_max: int = HARD_HEAD_MAX,
                       max_len: int = CONTEXT_LIMIT) -> EngineAdapter:
    from .fake import FAKE_MODEL_ID, FakeEngine
    engine = FakeEngine(tokenizer=tokenizer, max_len=max_len, head_max=head_max, latency_scale=latency_scale)
    return EngineAdapter(engine, FAKE_MODEL_ID, DEFAULT_CATEGORY, head_max, None)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)
