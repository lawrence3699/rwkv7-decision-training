"""Scorers for exported models (CONTRACTS section 4): ``MLXScorer`` and ``LlamaCppScorer``.

Both render with ``macjev.render.Renderer`` (same HF tokenizer ids as training/eval) and read
the readout rows only at slot positions. One question on an uncached state: a single fused pass
over state + question. Several questions: the shared state prefix once, then all question
suffixes together on copies of the prefix state (MLX: one right-padded batch; llama.cpp: one
multi-sequence decode); ``sequential`` (one question at a time) is kept as a reference path:

* verdict: score = h[slot] . w[" yes"] - h[slot] . w[" no"] per option (MLX computes
  ``h . (w_yes - w_no)`` exactly like ``macjev.readout.verdict_scores``; llama.cpp returns the two
  full-LM-head logits at the slot and subtracts them - the same quantity);
* letter: the letter-token logits at the single "Answer:" slot.

The full-vocabulary logits of every position are never materialised: MLX keeps only hidden
states and multiplies the gathered slot rows by the 2 (or K) readout rows of the tied
embedding (dequantised rows for affine-quantised models); llama.cpp sets batch.logits only at
slot positions (tools/macjev-score). Inputs over budget raise ``InputBudgetError`` in the
renderer and are reported as ``status=unsupported`` - nothing is truncated.

Budgets (2026-09-24): total input up to ``macjev.render.CONTEXT_LIMIT`` (25,600 tokens), header <= 2048;
llama.cpp runs with ``n_ctx`` = ``LLAMA_N_CTX`` (32768). Every ``MLXScorer`` bounds MLX's freed-buffer
cache (``cache_limit_gib``, default 2 GiB, process-wide, never raising a tighter host limit) and
``close()`` returns the cached buffers.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..eval.predictions import prediction_row
from ..paths import ROOT
from ..render import CONTEXT_LIMIT, HARD_HEAD_MAX, InputBudgetError, Renderer, canonical_probs

SCORE_BIN = ROOT / "tools" / "macjev-score" / "build" / "macjev-score"
PREFILL_CHUNK = 2048
# llama.cpp KV cells: the 25,600-token context limit + room for a batch of question suffixes on copies of the
# prefix (unified KV cells; each suffix <= HARD_HEAD_MAX). 32768 >= CONTEXT_LIMIT + 3 x HARD_HEAD_MAX.
LLAMA_N_CTX = 32768
assert LLAMA_N_CTX >= CONTEXT_LIMIT + 3 * HARD_HEAD_MAX
# MLX freed-buffer cache bound for every MLXScorer (review 2026-09-24: latency.py and scripts that build an
# MLXScorer directly ran with MLX's default, i.e. unbounded up to the memory limit). Same default as the engine.
MLX_SCORER_CACHE_GIB = 2.0


@dataclass
class Job:
    """One question on a shared prefix: suffix ids, slot positions (absolute), readout rows."""
    ids: list[int]
    slots: list[int]
    rows: list[int]


def _order_for(record: dict) -> list[int] | None:
    m = record.get("meta") or {}
    if record["question"]["t"] == "choice" and m.get("order") is not None:
        return list(m["order"])
    return None


class SlotScorer:
    """Backend-independent part: rendering, prefix grouping, readout arithmetic, prediction rows."""
    name = "slot"

    def __init__(self, tokenizer, readout: str = "verdict", max_len: int = CONTEXT_LIMIT, head_max: int = 2048):
        self.tokenizer = tokenizer
        self.readout = readout
        self.renderer = Renderer(tokenizer, readout, max_len=max_len, head_max=head_max)
        self.last_timing: dict = {}

    # -- backend hook ------------------------------------------------------------------
    def _run(self, prefix: list[int], jobs: list[Job]) -> tuple[list[list[list[float]]], dict]:
        """-> (per job: per slot: logits of job.rows), timing dict. Implemented by backends."""
        raise NotImplementedError

    # -- helpers -----------------------------------------------------------------------
    def _job(self, r) -> Job:
        rows = list(self.renderer.readout_rows(len(r.order)))
        return Job(ids=r.ids[r.prefix_len:], slots=list(r.slots), rows=rows)

    def _scores(self, r, raw: list[list[float]]) -> list[float]:
        """Rendered-order scores -> canonical option order."""
        if self.readout == "verdict":
            rendered = [row[0] - row[1] for row in raw]
        else:
            rendered = list(raw[0][:len(r.order)])
        return canonical_probs(rendered, r.order)

    def score_state(self, state: Any, questions: Sequence[dict], orders: Sequence | None = None,
                    head_max: int | None = None) -> tuple[list[list[float]], dict]:
        """Score several questions on one state with a shared prefix. Raises InputBudgetError."""
        rendered = [self.renderer.render(state, q, order=(orders[i] if orders else None), head_max=head_max)
                    for i, q in enumerate(questions)]
        prefix = rendered[0].ids[:rendered[0].prefix_len]
        for r in rendered[1:]:
            if r.ids[:r.prefix_len] != prefix:
                raise RuntimeError("state prefix differs between questions (renderer invariant broken)")
        raw, timing = self._run(prefix, [self._job(r) for r in rendered])
        timing = {**timing, "n_prefix": len(prefix), "n_suffix": [len(r.ids) - r.prefix_len for r in rendered]}
        self.last_timing = timing
        return [self._scores(r, x) for r, x in zip(rendered, raw)], timing

    def predict(self, records: list[dict]) -> list[dict]:
        rows = []
        t0 = time.time()
        for rec in records:
            meta = {"scorer": self.name, "readout": self.readout}
            try:
                r = self.renderer.render(rec["state"], rec["question"], order=_order_for(rec))
            except InputBudgetError as e:
                rows.append(prediction_row(rec, None, None, "unsupported", {**meta, "unsupported_reason": str(e)}))
                continue
            raw, timing = self._run(r.ids[:r.prefix_len], [self._job(r)])
            z = self._scores(r, raw[0])
            finite = all(v == v and abs(v) != float("inf") for v in z)
            rows.append(prediction_row(rec, z, len(r.ids), "ok", {**meta, "order": r.order, "finite": finite,
                                                                   "latency_ms": timing.get("total_ms")}))
        self.last_seconds = time.time() - t0
        return rows

    def logits(self, records: list[dict]) -> list[list[float]]:
        return [r["logits"] or [] for r in self.predict(records)]


# ------------------------------------------------------------------------------------ MLX
def _copy_cache(cache: list, batch: int = 1) -> list:
    """Independent copy of an mlx-lm prompt cache (KVCache / ArraysCache) - no array is mutated
    in place afterwards: KV copies are trimmed to ``offset`` so the next update re-allocates.
    ``batch`` > 1 replicates a batch-1 prefix state along the batch axis (one row per question)."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    def rep(a):
        return a if a is None or batch == 1 else mx.repeat(a, batch, axis=0)
    out = []
    for c in cache:
        n = copy.copy(c)
        if isinstance(c, KVCache):
            if c.keys is not None:
                n.keys = rep(c.keys[..., :c.offset, :])
                n.values = rep(c.values[..., :c.offset, :])
        elif isinstance(c, ArraysCache):
            n.cache = [rep(a) for a in c.cache]
        else:
            raise TypeError(f"unsupported cache type {type(c).__name__}")
        out.append(n)
    return out


class MLXScorer(SlotScorer):
    """mlx-lm ``qwen3_5`` model (bf16 or affine-quantised) -> slot scores from final hidden states."""

    def __init__(self, path: str | Path, readout: str = "verdict", max_len: int = CONTEXT_LIMIT, head_max: int = 2048,
                 name: str | None = None, keep_prefix: bool = True, batch_questions: bool = True,
                 fuse_single: bool = True, max_batch: int = 16, compute_dtype: str | None = None,
                 cache_limit_gib: float | None = MLX_SCORER_CACHE_GIB):
        import mlx.core as mx
        from mlx_lm import load
        from ..runtime.engine import set_mlx_cache_limit
        self.mx = mx
        # bounded before the first allocation; process-wide, never raises a tighter limit set by the host
        self.cache_limit_bytes = set_mlx_cache_limit(cache_limit_gib)
        self.path = Path(path)
        self.model, _ = load(str(self.path))
        self.compute_dtype = compute_dtype
        if compute_dtype:             # e.g. "float32": bf16 weights upcast once, fp32 activations
            self.model.set_dtype(getattr(mx, compute_dtype))
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(self.path))
        super().__init__(tok, readout, max_len, head_max)
        # Qwen3.5 (mlx-lm qwen3_5) wraps the text model in ``language_model``; plain decoders such as
        # the MiniCPM5 ``llama`` arm (untied lm_head) expose ``model`` / ``lm_head`` / ``args`` directly.
        lm = getattr(self.model, "language_model", self.model)
        self.lm = lm
        self.inner = lm.model
        args = getattr(lm, "args", None) or getattr(self.model, "args", None)
        self.tied = bool(getattr(args, "tie_word_embeddings", True)) or not hasattr(lm, "lm_head")
        self.keep_prefix = keep_prefix
        self.batch_questions, self.fuse_single, self.max_batch = batch_questions, fuse_single, max_batch
        self._cached: tuple[tuple, list] | None = None
        self._rows_cache: dict = {}
        cfg = json.loads((self.path / "config.json").read_text())
        q = cfg.get("quantization")
        self.variant = f"affine{q['bits']}-g{q['group_size']}" if q else "bf16"
        if compute_dtype:
            self.variant += f"-{compute_dtype}act"
        self.name = name or f"mlx:{self.variant}:{readout}"

    def _rows(self, ids: tuple[int, ...]):
        """Readout rows [K, d] in the model's weight dtype (dequantised if quantised)."""
        mx = self.mx
        if ids not in self._rows_cache:
            idx = mx.array(list(ids))
            if self.tied:
                w = self.inner.embed_tokens(idx)              # QuantizedEmbedding dequantises the rows
            else:
                head = self.lm.lm_head
                if hasattr(head, "scales"):
                    b = getattr(head, "biases", None)
                    w = mx.dequantize(head.weight[idx], head.scales[idx], b[idx] if b is not None else None,
                                      head.group_size, head.bits, mode=getattr(head, "mode", "affine"))
                else:
                    w = head.weight[idx]
            mx.eval(w)
            self._rows_cache[ids] = w
        return self._rows_cache[ids]

    def _make_cache(self) -> list:
        if hasattr(self.model, "make_cache"):
            return self.model.make_cache()
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(self.model)

    def _prefill(self, prefix: list[int]) -> list:
        mx = self.mx
        key = tuple(prefix)
        if self.keep_prefix and self._cached is not None and self._cached[0] == key:
            return self._cached[1]
        cache = self._make_cache()
        for s in range(0, len(prefix), PREFILL_CHUNK):
            self.inner(mx.array(prefix[s:s + PREFILL_CHUNK])[None], cache=cache)
            mx.eval([c.state for c in cache])
        if self.keep_prefix:
            self._cached = (key, cache)
        return cache

    def _slot_hidden(self, ids: list[int], cache, base: int, slots: list[int]):
        """Run ``ids`` (absolute start ``base``) on ``cache``; hidden states [S, d] at ``slots``.
        Chunks before the one holding the first slot are prefilled without keeping outputs."""
        mx = self.mx
        lo = min(slots) - base
        cut = (lo // PREFILL_CHUNK) * PREFILL_CHUNK if len(ids) > PREFILL_CHUNK else 0
        for s in range(0, cut, PREFILL_CHUNK):
            self.inner(mx.array(ids[s:s + PREFILL_CHUNK])[None], cache=cache)
            mx.eval([c.state for c in cache])
        h = self.inner(mx.array(ids[cut:])[None], cache=cache)[0]
        return h[mx.array([x - base - cut for x in slots])]

    def _readout(self, hs, rows):
        mx = self.mx
        w = self._rows(tuple(rows))                                             # [K, d]
        if self.readout == "verdict" and len(rows) == 2:
            d = (w[0] - w[1]).astype(mx.float32)                               # same op order as readout.py
            v = hs.astype(mx.float32) @ d
            return mx.stack([v, mx.zeros_like(v)], axis=1)                     # yes - no stored as (v, 0)
        return hs.astype(mx.float32) @ w.astype(mx.float32).T

    def _run(self, prefix, jobs):
        """One question on an uncached prefix: a single pass over prefix + question (the prefix
        state is then not kept). Otherwise: prefix pass (or cached prefix), then all questions
        together as one right-padded batch on copies of the prefix state (``batch_questions``;
        right padding never changes earlier positions of a causal / recurrent model and slots
        lie inside each question), or one question at a time when batching is off or a
        question is longer than PREFILL_CHUNK."""
        mx = self.mx
        t0 = time.perf_counter()
        n_prefix = len(prefix)
        reused = self.keep_prefix and self._cached is not None and self._cached[0] == tuple(prefix)
        if len(jobs) == 1 and not reused and self.fuse_single:
            job = jobs[0]
            sc = self._readout(self._slot_hidden(list(prefix) + list(job.ids), self._make_cache(), 0,
                                                 job.slots), job.rows)
            mx.eval(sc)
            ms = (time.perf_counter() - t0) * 1000
            return [sc.tolist()], {"prefix_ms": 0.0, "question_ms": [ms], "total_ms": ms, "prefix_reused": False,
                                   "mode": "fused"}
        cache = self._prefill(prefix) if prefix else None
        t_prefix = (time.perf_counter() - t0) * 1000
        out, q_ms, mode = [None] * len(jobs), [], "sequential"
        batchable = [i for i, j in enumerate(jobs) if len(j.ids) <= PREFILL_CHUNK]
        if self.batch_questions and len(batchable) > 1:
            mode = "batched"
            t1 = time.perf_counter()
            for g in range(0, len(batchable), self.max_batch):
                grp = batchable[g:g + self.max_batch]
                L = max(len(jobs[i].ids) for i in grp)
                pad = jobs[grp[0]].ids[-1]
                x = mx.array([jobs[i].ids + [pad] * (L - len(jobs[i].ids)) for i in grp])
                c = _copy_cache(cache, len(grp)) if cache is not None else self._make_cache()
                h = self.inner(x, cache=c)                                      # [B, L, d]
                scs = [self._readout(h[b][mx.array([s - n_prefix for s in jobs[i].slots])], jobs[i].rows)
                       for b, i in enumerate(grp)]
                mx.eval(scs)
                for b, i in enumerate(grp):
                    out[i] = scs[b].tolist()
            per = (time.perf_counter() - t1) * 1000 / len(batchable)
            q_ms = [per if i in batchable else None for i in range(len(jobs))]
        else:
            q_ms = [None] * len(jobs)
        for i, job in enumerate(jobs):
            if out[i] is not None:
                continue
            t1 = time.perf_counter()
            c = _copy_cache(cache) if cache is not None else self._make_cache()
            sc = self._readout(self._slot_hidden(job.ids, c, n_prefix, job.slots), job.rows)
            mx.eval(sc)
            out[i] = sc.tolist()
            q_ms[i] = (time.perf_counter() - t1) * 1000
        return out, {"prefix_ms": 0.0 if reused else t_prefix, "question_ms": q_ms,
                     "total_ms": (time.perf_counter() - t0) * 1000, "prefix_reused": reused, "mode": mode}

    def close(self):
        """Drop the kept prefix state and return MLX's cached buffers (the model itself stays loaded)."""
        self._cached = None
        self._rows_cache = {}
        self.mx.clear_cache()

    def describe(self) -> dict:
        import mlx.core as mx
        return {"scorer": self.name, "backend": "mlx", "variant": self.variant, "path": str(self.path),
                "mlx": mx.__version__, "readout": self.readout, "max_len": self.renderer.max_len,
                "cache_limit_bytes": self.cache_limit_bytes}


# ------------------------------------------------------------------------------ llama.cpp
class LlamaCppScorer(SlotScorer):
    """GGUF via tools/macjev-score (persistent libllama process, JSON lines over stdin/stdout)."""

    def __init__(self, gguf: str | Path, tokenizer: str | Path, readout: str = "verdict", max_len: int = CONTEXT_LIMIT,
                 head_max: int = 2048, name: str | None = None, n_ctx: int = LLAMA_N_CTX, n_ubatch: int = 1024,
                 flash_attn: str = "auto", keep_prefix: bool = True, binary: str | Path | None = None,
                 stderr_path: str | Path | None = None, mode: str = "auto", n_seq_max: int = 17,
                 n_outputs_max: int = 256):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tokenizer))
        super().__init__(tok, readout, max_len, head_max)
        self.gguf = Path(gguf)
        self.keep_prefix = keep_prefix
        self.mode = mode          # auto: fused single question / batched questions (see macjev-score.cpp)
        binary = Path(binary or SCORE_BIN)
        if not binary.exists():
            raise FileNotFoundError(f"{binary} missing; run tools/macjev-score/build.sh")
        self._err = open(stderr_path, "ab") if stderr_path else subprocess.DEVNULL
        self.proc = subprocess.Popen([str(binary), "--model", str(self.gguf), "--n-ctx", str(n_ctx),
                                      "--n-ubatch", str(n_ubatch), "--flash-attn", flash_attn,
                                      "--n-seq-max", str(n_seq_max), "--n-outputs-max", str(n_outputs_max)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
                                     text=True, bufsize=1)
        self._lock = threading.Lock()
        ready = json.loads(self.proc.stdout.readline() or '{"ready": false, "error": "no output"}')
        if not ready.get("ready"):
            raise RuntimeError(f"macjev-score failed to start: {ready}")
        self.info = ready
        self.name = name or f"llamacpp:{self.gguf.stem}:{readout}"

    def request(self, req: dict) -> dict:
        with self._lock:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("macjev-score exited")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"macjev-score: {resp['error']}")
        return resp

    def _run(self, prefix, jobs, share_prefix: bool = True):
        t0 = time.perf_counter()
        resp = self.request({"prefix": prefix, "share_prefix": share_prefix, "keep_prefix": self.keep_prefix,
                             "mode": self.mode,
                             "questions": [{"ids": j.ids, "slots": j.slots, "rows": j.rows} for j in jobs]})
        out = []
        for res in resp["results"]:
            out.append([[float("nan") if v is None else v for v in row] for row in res["scores"]])
        t = resp["timing"]
        return out, {"prefix_ms": t["prefix_ms"], "question_ms": t["question_ms"], "engine_total_ms": t["total_ms"],
                     "total_ms": (time.perf_counter() - t0) * 1000, "prefix_reused": resp["prefix_reused"],
                     "mode": resp.get("mode")}

    def close(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        if self._err not in (None, subprocess.DEVNULL):
            self._err.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def describe(self) -> dict:
        return {"scorer": self.name, "backend": "llama.cpp", "gguf": str(self.gguf), "readout": self.readout,
                "desc": self.info.get("desc"), "n_ctx": self.info.get("n_ctx"), "n_ubatch": self.info.get("n_ubatch")}
