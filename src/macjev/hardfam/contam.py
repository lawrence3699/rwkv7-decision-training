"""Contamination gates for generated hard-family data (V3_2B_EXECUTION_PLAN section 4.2, design section 7.6).

Every generated item (blueprint, question text, realized narrative) is checked against PROTECTED text: the public
benchmark items under ``data/external/jevbench_v1.4.1/datasets/public``, our own sealed suites
(``data/eval-v3/*/rows.jsonl``, ``mac_gate_test/goal_done_rows.jsonl``), the typed-decisions test built by
``macjev.eval.suites.build_typed_test`` and the other sealed suites registered in ``macjev.eval.suites`` (t4, apps,
massive51, ag_news_full, emotion_full; ``flip`` is a re-ordering of t4 rows, so it adds no text) -- all built from the
pinned LOCAL downloads only (network fetch is disabled while building; a suite that is not available locally is
skipped and listed in the manifest). Only this builder reads those files, only in code, and only DERIVED, HASHED
indices are written under ``data/synth-v4/_gates/`` -- never raw text. Logs and reports carry counts only.

Protected sources are pluggable: ``add_protected_source(path_glob, reader)`` registers another directory of test items
(read only here, hashed only); a registered source with no files yet is listed as ``pending_sources`` in the
manifest and is picked up by the next build. The Decision Index 0.2 export (``data/external/decision_index_v0.2/
export/items.jsonl``, fields ``benchmark_name``/``state_text``/``questions[].instructions``/``questions[].options[].
{key,text}``) is registered by default; other layouts pass a ``JsonlFields`` spec (dotted paths, ``[]`` = every list
element) or their own reader. Datasets named like GPQA or HLE (Humanity's Last Exam) are never read by any builder
here (see ``EXCLUDED_SOURCE_PATTERNS``; files, rows and reference builders whose name/source matches are skipped and
counted) and any training item whose source/dataset field matches is dropped by ``check_item`` (reason ``source``).

Generic-vocabulary reference: a capped, deterministic, domain-diverse sample of TRAIN splits only --
``data/master-v3/raw/*/train.jsonl`` (every builder: general, intent, long_qa/long_retrieval/long_table/long_typed,
mac_*, nli, theme_*, typed_*) plus ``data/synth-v4/public/*/train.jsonl`` (CUAD, ShaRC, TAT-QA, DROP, HelpSteer2,
MuSiQue, ...; contracts, rules, reports, chat). Never an eval suite, dev/cal/test file or protected source. It
supplies (a) the reference 8-grams, (b) entity counts and (c) per-"unit" document frequencies (unit = a word, or a CJK
character bigram), stored hashed in ``ref_unit_*.npy``; they tell ordinary vocabulary (policy words like "payable",
"reimbursed", "supersedes" ...) from specific tokens. Chinese has no word boundaries and the pool has little Chinese
prose, so CJK runs are first segmented (forward maximum match) with the multi-character CJK tokens of the pinned base
model's tokenizer vocabulary (``vocab_cjk_hash.npy``, hashed); only bigrams of adjacent characters that no vocabulary
word explains (invented names, rare terms) are candidate rare units -- the seam between two ordinary words is not.

Four gates (any one fired -> drop the item):

1. ``ngram8``   hashed 8-grams. Text -> ``macjev.schema.normalise_text`` -> tokens (word runs; every CJK/kana
                character is its own token with half weight, so a window spans 8 words or 16 CJK characters). Each
                window is hashed with sha1 over the space-joined tokens; the first 8 bytes are stored (uint64).
                Windows that also occur in the reference sample or in more than ``NGRAM_MAX_DF`` protected docs of our
                own eval suites (templates) are left out of the index (public-benchmark windows are never DF-filtered).
                Matched windows are merged into SPANS (maximal runs of overlapping/adjacent matched windows; the
                same span text counts once per item). A span is SPECIFIC when it contains at least one unit whose
                reference document frequency is <= ``NGRAM_RARE_DF`` (a name, code, unusual number or rare word),
                otherwise GENERIC (ordinary connective / boilerplate prose). Gate: a span of >= ``NGRAM_LONG_UNITS``
                half-units (12 words / 24 CJK chars), or >= ``NGRAM_MIN_SPECIFIC_SPANS`` (2) distinct specific
                spans, or >= ``NGRAM_MIN_ANY_SPANS`` distinct spans of any kind. One short matched phrase never
                fires, whatever its vocabulary (calibrated with ``calibrate``: <= 1% of synthetic teacher-style
                narratives fire, >= 95% of planted 12-word verbatim copies of protected items are caught).
2. ``minhash``  MinHash, 128 permutations over 5-gram word shingles (10 CJK characters), LSH with 64 bands x 2
                rows. Template shingles (in > ``NGRAM_MAX_DF`` docs of our own suites: shared prompt / instruction /
                option-description text; public-benchmark docs are never counted) are removed from both sides first,
                so two rows that only share a prompt template do not match. Protected docs are then indexed as
                windows of 256 shingles (stride 64) and queries as windows of
                256 shingles (stride 128), so near-copies of a section of a long document are caught. Gate:
                estimated Jaccard >= 0.3 with any protected window (windows with < 10 shingles are skipped;
                short texts are covered by gate 1).
3. ``entity``   rare-entity blacklist: capitalized multi-word names, product/org codes (letters+digits), CamelCase
                names and unusual numbers with units/currency found in protected text but rare (<= ``ENT_REF_MAX``
                occurrences) in the reference sample. Eval-suite entities must also be specific (<= ``ENT_MAX_DF``
                protected docs). Generic values are never blacklisted: numbers need >= ``ENT_MIN_SIG_DIGITS``
                significant digits ($1,300 / 2,500 kg / 45% are not entities, $1,275 / 12.5% are) and a multi-word
                name needs at least one word that is rare in the reference pool (<= ``ENT_WORD_RARE_DF`` docs), so
                title-cased generic nouns and common first/last-name pairs drop out. The public real-world datasets
                (``sealed:*`` sources and registered external test sets) do not feed this gate (their names are world
                knowledge). Chinese organisation names (2-12 CJK characters + 有限公司/集团/银行/医院/大学/...;
                alternatives = the suffix with its last 3..8 core characters) are extracted too. Stored as sha1
                hashes.
                Gate: >= 2 distinct blacklisted entities in one item, at least one of them a name/code.
4. ``scenario`` scenario signature: mechanism class x hashed option-name set. Public-benchmark signatures come
                ONLY from structured fields (``family`` and the criteria option names, hashed in code; the mechanism
                class is stored hashed too). Generic names (``need_more_info``, ``true``/``false``,
                ``approve``/``deny`` ...) are dropped. Gate: option-name Jaccard >= 0.5 with >= 2 shared specific
                names (whatever the mechanism -- the public items carry no structured domain, so the gate is the
                stricter superset of "same domain x mechanism x options"; ``same_mechanism`` is reported with each
                hit).

The manifest records every parameter, input sha256 and index-file sha256; ``gates_fingerprint()`` (sha256 of the
manifest + the check-time settings + the source exclusion list) changes whenever the indices or any setting change
-- use it as a cache key for verdicts.

API::

    build_gates(out_dir=GATES_DIR)            # reads protected sources + reference sample, writes indices
    g = load_gates()                          # cached; numpy arrays are memory-mapped
    check_text(text) -> list[dict]            # per-gate hits (``fired`` says whether the gate threshold is met)
    check_item(item_or_record, text=None) -> {"drop", "reasons", "hits", ...}
    check_batch(objs) -> {"n", "dropped", "by_gate", "by_source", "dropped_ids", "gates_fingerprint"}
    gates_fingerprint() -> str                # content hash of the built indices + check settings (cache key)
    add_protected_source(path_glob, reader=None, *, name=..., fields=JsonlFields(...))   # before build_gates
    add_excluded_source(label, regex); excluded_source(name) -> label | None
    calibrate() -> counts                     # false positives on synthetic narratives + planted-copy recall

CLI::

    PYTHONPATH=src:. python -m macjev.hardfam.contam build [--workers 8]
    PYTHONPATH=src:. python -m macjev.hardfam.contam check --in items.jsonl [--out report.json]
    PYTHONPATH=src:. python -m macjev.hardfam.contam probe [--n 100000]   # speed + false-positive probe on pool text
    PYTHONPATH=src:. python -m macjev.hardfam.contam probe-engines [--n 300]  # precision on generated hard-family items
    PYTHONPATH=src:. python -m macjev.hardfam.contam calibrate [--plants 400]   # FP / recall calibration (counts only)
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from ..paths import DATA_V3, EVAL_V3, ROOT
from ..schema import normalise_text

CONTAM_VERSION = "contam-v3"
GATES_DIR = ROOT / "data" / "synth-v4" / "_gates"
JEVBENCH_PUBLIC = ROOT / "data" / "external" / "jevbench_v1.4.1" / "datasets" / "public"
REF_RAW = DATA_V3 / "raw"
REF_PUBLIC = ROOT / "data" / "synth-v4" / "public"
REF_ROOTS = (REF_RAW, REF_PUBLIC)       # generic-vocabulary reference: train.jsonl of every builder under these
DI_V02_EXPORT = ROOT / "data" / "external" / "decision_index_v0.2" / "export"
VOCAB_REPO = "Qwen/Qwen3.5-2B"         # base model whose tokenizer vocabulary marks ordinary Chinese words
VOCAB_MAX_CHARS = 8                    # longest vocabulary word used for CJK segmentation

# ---- parameters (all recorded in the manifest)
NGRAM_UNITS = 16            # window weight in half-units: word = 2, CJK char = 1  -> 8 words / 16 CJK chars
SHINGLE_UNITS = 10          # 5 words / 10 CJK chars
NUM_PERM = 128
BANDS, ROWS = 64, 2
MH_CHUNK = 256              # shingles per MinHash window
MH_STRIDE_INDEX = 64
MH_STRIDE_QUERY = 128
MH_MIN_SHINGLES = 10
MINHASH_GATE = 0.3
ENTITY_GATE = 2
ENT_REF_MAX = 1
ENT_MAX_DF = 5
ENT_MIN_LEN = 4
ENT_MIN_SIG_DIGITS = 3      # numbers need >= 3 significant digits (1,300 -> "13" is generic; 1,275 is not)
ENT_WORD_RARE_DF = 3        # a multi-word name needs one word in <= 3 reference docs
ENT_MIN_NON_NUMERIC = 1     # the entity gate needs >= 1 name/code among its hits (numbers alone never fire)
SCENARIO_GATE = 0.5
SCENARIO_MIN_SHARED = 2
NGRAM_MAX_DF = 50
NGRAM_LONG_UNITS = 24       # a matched span of 12 words / 24 CJK chars always fires
NGRAM_RARE_DF = 20          # a span is specific when one of its units is in <= 20 reference docs
NGRAM_MIN_SPECIFIC_SPANS = 2  # ... or >= 2 distinct specific spans
NGRAM_MIN_ANY_SPANS = 4     # ... or >= 4 distinct matched spans of any kind
REF_ROWS_PER_BUILDER = 3000
REF_CHARS_PER_ROW = 8000
REF_CHARS_PER_BUILDER = 6_000_000
PERM_SEED = 20260925
MERSENNE_P = np.uint64(4294967311)      # prime > 2^32; (a*x + b) stays < 2^64 for a, x, b < 2^32
MASK32 = np.uint64(0xFFFFFFFF)
JEV_SOURCE = "public_bench"             # neutral source name used in every stored file and report

GENERIC_OPTIONS = frozenset({
    "need_more_info", "true", "false", "yes", "no", "other", "others", "none", "unknown", "abstain", "unclear",
    "not_applicable", "n_a", "na", "neither", "both", "approve", "deny", "reject", "accept", "escalate", "allow",
    "block", "insufficient_info", "cannot_determine", "cannot_tell", "undecided", "pass", "fail", "valid", "invalid",
    "correct", "incorrect", "positive", "negative", "neutral", "high", "medium", "low",
    # generic status / outcome labels (any question of that shape would use them; not scenario evidence)
    "late", "on_time", "early", "overdue", "not_overdue", "eligible", "ineligible", "not_eligible", "compliant",
    "non_compliant", "not_compliant", "covered", "not_covered", "in_scope", "out_of_scope", "required",
    "not_required", "safe", "unsafe", "likely", "unlikely", "sufficient", "insufficient", "complete", "incomplete",
    "supported", "unsupported", "contradicted", "entailed", "relevant", "irrelevant", "spam", "not_spam", "ham",
    # Shared decision ontologies are not scenario identities. Text, entity and
    # source-specific gates still inspect the input itself.
    "execute", "inspect", "ask", "ask_user", "continue", "human_review", "observe", "stop",
    "entailment", "contradiction", "code", "math_or_logic", "writing", "factual_lookup", "data_analysis", "chitchat",
    "technical_support", "product_support", "customer_service", "it_support", "billing_and_payments",
    "returns_and_exchanges", "service_outages_and_maintenance", "sales_and_pre_sales", "human_resources", "general_inquiry",
    "technical support", "product support", "customer service", "it support", "billing and payments",
    "returns and exchanges", "service outages and maintenance", "sales and pre-sales", "human resources", "general inquiry",
    "increase", "decrease", "same", "more", "less", "equal", "before", "after", "earlier", "later", "open", "closed",
    "active", "inactive", "expired", "not_expired", "applies", "does_not_apply"})

# public-bench family label -> mechanism class; our family code -> mechanism class (same vocabulary on both sides)
MECHANISM_CLASS = {
    "long_policy": "policy", "policy": "policy", "multi_hop": "multi_hop", "temporal_numeric": "temporal_numeric",
    "probability": "probability", "tradeoff": "tradeoff", "ambiguous": "ambiguity", "adversarial": "adversarial",
    "trap": "adversarial", "judge_hard": "judge", "adequacy": "judge", "routing": "routing",
    "routing_hard": "routing", "tool_selection": "routing", "extraction": "extraction", "fact": "fact",
    "intent": "intent", "ordinal": "ordinal",
    "F1": "policy", "F2": "multi_hop", "F3": "temporal_numeric", "F4": "probability", "F5": "tradeoff",
    "F6": "ambiguity", "F7": "policy", "F8": "adversarial", "F9": "judge", "F10": "routing", "F11": "extraction",
}


# ---------------------------------------------------------------------------------------------- source exclusion
# Datasets that are never read by any builder here and never allowed into training data (matched against dataset
# names, ``source`` fields, file paths; case-insensitive after NFKC). GPQA's authors ask that its questions not be
# posted and HLE (Humanity's Last Exam) is gated; neither is ever downloaded.
EXCLUDED_SOURCE_PATTERNS: dict[str, str] = {
    "gpqa": r"gpqa",
    "hle": r"(?<![a-z0-9])hle(?![a-z0-9])|humanity\W*s?\W*last\W*exam|humanitys?[_\-]?last[_\-]?exam",
}
_EXCL_RE: dict[tuple, dict[str, re.Pattern]] = {}


def add_excluded_source(label: str, pattern: str) -> None:
    """Exclude another dataset by regex (applied to casefolded NFKC names). Part of ``gates_fingerprint()``."""
    re.compile(pattern)
    EXCLUDED_SOURCE_PATTERNS[label] = pattern


def excluded_source(name: Any) -> str | None:
    """Label of the exclusion rule matching a dataset name / source / path (``None`` = allowed)."""
    if name is None:
        return None
    key = tuple(sorted(EXCLUDED_SOURCE_PATTERNS.items()))
    if key not in _EXCL_RE:
        _EXCL_RE.clear()
        _EXCL_RE[key] = {k: re.compile(v) for k, v in key}
    s = unicodedata.normalize("NFKC", str(name)).casefold().replace("’", "'")
    for label, rx in _EXCL_RE[key].items():
        if rx.search(s):
            return label
    return None


def is_excluded_source(name: Any) -> bool:
    return excluded_source(name) is not None


SOURCE_FIELDS = ("source", "dataset", "dataset_name", "benchmark", "benchmark_name", "origin", "repo", "hf_repo")


def record_source_names(d: dict) -> list[str]:
    """Dataset-name-like fields of a record / item (top level, ``meta``, ``provenance``)."""
    out = []
    for holder in (d, d.get("meta") or {}, d.get("provenance") or {}):
        if not isinstance(holder, dict):
            continue
        for k in SOURCE_FIELDS:
            v = holder.get(k)
            if isinstance(v, str) and v:
                out.append(v)
            elif isinstance(v, (list, tuple)):
                out += [str(x) for x in v if isinstance(x, str)]
    return out


def mechanism_class(family: str | None) -> str:
    return MECHANISM_CLASS.get(family or "", family or "")


def mech_hash(family: str | None) -> str:
    """Hashed mechanism class (the stored form; never the plain label)."""
    m = mechanism_class(family)
    return hashlib.sha1(("mech:" + m).encode()).hexdigest()[:16] if m else ""


# ---------------------------------------------------------------------------------------------- tokenisation
_CJK = "぀-ヿ㐀-䶿一-鿿豈-﫿"
_TOKEN_RE = re.compile(f"[{_CJK}]|[^\\W_{_CJK}]+(?:[.,'’][^\\W_{_CJK}]+)*")
_CJK_RE = re.compile(f"[{_CJK}]")


def tokenize(text: str) -> tuple[list[str], np.ndarray]:
    """Normalised tokens and their weights in half-units (CJK/kana character = 1, anything else = 2)."""
    toks = _TOKEN_RE.findall(normalise_text(text))
    w = np.fromiter((1 if (len(t) == 1 and _CJK_RE.match(t)) else 2 for t in toks), dtype=np.int64, count=len(toks))
    return toks, w


def _windows(w: np.ndarray, units: int) -> tuple[np.ndarray, np.ndarray]:
    """Start/end token indices of every window whose weight first reaches ``units`` (no partial tail windows)."""
    n = len(w)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    cum = np.concatenate([[0], np.cumsum(w)])
    ends = np.searchsorted(cum, cum[:-1] + units, side="left")
    starts = np.arange(n)
    ok = ends <= n
    return starts[ok], ends[ok]


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode("utf-8")).digest()[:8], "big")


def ngram_windows(toks: list[str], w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(starts, ends, hashes) of every 8-word / 16-CJK-char window, in text order."""
    starts, ends = _windows(w, NGRAM_UNITS)
    if not len(starts):
        return starts, ends, np.zeros(0, np.uint64)
    arr = np.fromiter((_h64(" ".join(toks[s:e])) for s, e in zip(starts.tolist(), ends.tolist())),
                      dtype=np.uint64, count=len(starts))
    return starts, ends, arr


def ngram_hashes(text: str) -> np.ndarray:
    """Sorted unique uint64 (first 8 bytes of sha1) of every 8-word / 16-CJK-char window of one text segment."""
    toks, w = tokenize(text)
    return np.unique(ngram_windows(toks, w)[2])


def units_of(toks: list[str]) -> list[str]:
    """Vocabulary units of a token run: every non-CJK token, and every bigram of adjacent CJK characters (a lone
    CJK character is its own unit). Used for the reference document frequencies."""
    out: list[str] = []
    run: list[str] = []

    def flush():
        if len(run) == 1:
            out.append(run[0])
        out.extend(run[i] + run[i + 1] for i in range(len(run) - 1))
        run.clear()
    for t in toks:
        if len(t) == 1 and _CJK_RE.match(t):
            run.append(t)
        else:
            flush()
            out.append(t)
    flush()
    return out


def unit_hash(u: str) -> int:
    return _h64("unit:" + u)


def _default_vocab_file() -> Path | None:
    try:
        from ..paths import base_dir
        p = base_dir(VOCAB_REPO) / "vocab.json"
        return p if p.exists() else None
    except Exception:  # noqa: BLE001 -- model not downloaded: no vocabulary signal (recorded in the manifest)
        return None


VOCAB_FILE = _default_vocab_file()


def _byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-level BPE byte->unicode table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def vocab_word_hash(w: str) -> int:
    return _h64("vw:" + w)


def vocab_cjk_words(vocab_file: Path | str) -> np.ndarray:
    """Sorted unique hashes of every all-CJK vocabulary token of 2..``VOCAB_MAX_CHARS`` characters (byte-level BPE
    ``vocab.json``, or a JSON list of plain strings)."""
    data = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
    tokens = sorted(data) if isinstance(data, dict) else sorted(str(t) for t in data)
    dec = _byte_decoder() if isinstance(data, dict) else None
    pairs: set[str] = set()
    for t in tokens:
        if dec is not None:
            try:
                t = bytes(dec[ch] for ch in t).decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                continue
        t = normalise_text(t).strip()
        if 2 <= len(t) <= VOCAB_MAX_CHARS and all(_CJK_RE.match(ch) for ch in t):
            pairs.add(t)
    return np.unique(np.fromiter((vocab_word_hash(u) for u in sorted(pairs)), dtype=np.uint64, count=len(pairs)))


def unit_hashes(toks: list[str]) -> np.ndarray:
    us = units_of(toks)
    return np.unique(np.fromiter((unit_hash(u) for u in us), dtype=np.uint64, count=len(us)))


# ---------------------------------------------------------------------------------------------- MinHash
def _perm_params() -> tuple[np.ndarray, np.ndarray]:
    import random
    rng = random.Random(PERM_SEED)
    a = np.array([rng.randrange(1, 1 << 32) for _ in range(NUM_PERM)], dtype=np.uint64)
    b = np.array([rng.randrange(0, 1 << 32) for _ in range(NUM_PERM)], dtype=np.uint64)
    return a, b


_PERM_A, _PERM_B = _perm_params()
_SALT = np.array([0x9E3779B97F4A7C15 ^ (i * 0x632BE59BD9B4E019) & 0xFFFFFFFFFFFFFFFF for i in range(12)],
                 dtype=np.uint64)
_MUL = np.array([(0xBF58476D1CE4E5B9 + 2 * i * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF | 1 for i in range(12)],
                dtype=np.uint64)


def _tok32(toks: list[str]) -> np.ndarray:
    return np.fromiter((zlib.crc32(t.encode("utf-8")) for t in toks), dtype=np.uint64, count=len(toks))


def shingle_hashes(text: str) -> np.ndarray:
    """32-bit hashes (as uint64) of every 5-word / 10-CJK-char shingle, in text order."""
    toks, w = tokenize(text)
    starts, ends = _windows(w, SHINGLE_UNITS)
    if not len(starts):
        return np.zeros(0, np.uint64)
    t = _tok32(toks)
    n = len(toks)
    lens = ends - starts
    h = np.zeros(len(starts), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for o in range(int(lens.max())):
            m = lens > o
            idx = np.minimum(starts + o, n - 1)
            h = np.where(m, h + (t[idx] ^ _SALT[o]) * _MUL[o], h)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h & MASK32


def _perm_values(sh: np.ndarray) -> np.ndarray:
    return (((sh[:, None] * _PERM_A[None, :]) + _PERM_B[None, :]) % MERSENNE_P & MASK32).astype(np.uint32)


def minhash_windows(sh: np.ndarray, stride: int) -> np.ndarray:
    """(n_windows, NUM_PERM) uint32 signatures of windows of ``MH_CHUNK`` shingles every ``stride`` shingles."""
    n = len(sh)
    if n < MH_MIN_SHINGLES:
        return np.zeros((0, NUM_PERM), np.uint32)
    vals = _perm_values(sh)
    if n <= MH_CHUNK:
        return vals.min(axis=0, keepdims=True)
    k = MH_CHUNK // stride
    block_starts = np.arange(0, n, stride)
    blocks = np.minimum.reduceat(vals, block_starts, axis=0)          # min of each stride-sized block
    n_aligned = (n - MH_CHUNK) // stride + 1                          # windows fully made of whole blocks
    win = blocks[:n_aligned].copy()
    for j in range(1, k):
        np.minimum(win, blocks[j:j + n_aligned], out=win)
    if (n - MH_CHUNK) % stride:
        win = np.vstack([win, vals[n - MH_CHUNK:].min(axis=0, keepdims=True)])
    return win


def _band_keys(sigs: np.ndarray) -> np.ndarray:
    """(BANDS, n) uint64 band keys: two 32-bit minima packed."""
    s = sigs.astype(np.uint64)
    return ((s[:, 0::2] << np.uint64(32)) | s[:, 1::2]).T.copy()


# ---------------------------------------------------------------------------------------------- entities
_NAME_RE = re.compile(r"\b[A-Z][A-Za-z0-9&'’\-]+(?:\s+(?:(?:of|and|for|the|de|du|la|van|von)\s+)?"
                      r"[A-Z][A-Za-z0-9&'’\-]+)+")
_CODE_RE = re.compile(r"(?<![\w\-,.$€£¥￥/])(?=[A-Za-z0-9\-/]*\d)(?=[A-Za-z0-9\-/]*[A-Za-z])[A-Za-z0-9]+(?:[\-/][A-Za-z0-9]+)*"
                      r"(?![\w\-])")
_CAMEL_RE = re.compile(r"\b[A-Z]?[a-z]+[A-Z][A-Za-z]+\b")
_UNITS = ("%|percent|kg|mg|g|km|cm|mm|m|ml|l|lb|lbs|oz|mph|km/h|kwh|mwh|kw|mw|mb|gb|tb|ms|usd|eur|gbp|cny|rmb|jpy|aud|"
          "元|万元|亿元|美元|欧元|英镑|公斤|千克|克|公里|千米|米|毫升|升|小时|分钟|天|个月|周|％")
_NUM_UNIT_RE = re.compile(r"(?:[$€£¥￥]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|bn|million|billion))?"
                          rf"|\d[\d,]*(?:\.\d+)?\s?(?:{_UNITS}))(?![A-Za-z])", re.IGNORECASE)
ZH_ORG_MIN_CORE, ZH_ORG_MAX_CORE = 3, 8
_ZH_ORG_RE = re.compile(r"([一-鿿]{2,12}?)(股份有限公司|有限责任公司|有限公司|集团|银行|医院|大学|学院|研究院|研究所|"
                        r"事务所|基金会|协会)")
_LEADING_WORDS = re.compile(r"^(?:the|a|an|this|that|our|your|dear|hi|hello|mr|mrs|ms|dr)\s+", re.IGNORECASE)


_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def significant_digits(m: str) -> int:
    """Significant digits of the (first) number in ``m``: leading zeros never count, trailing zeros of an integer
    and of a decimal fraction do not count ("$1,300" -> 2, "2,500 kg" -> 2, "12.50%" -> 3, "0.05" -> 1)."""
    num = _NUM_RE.search(m)
    if not num:
        return 0
    s = num.group(0).replace(",", "")
    if "." in s:
        ip, fp = s.split(".", 1)
        digits = (ip + fp.rstrip("0")).lstrip("0")
        return len(digits) if fp.rstrip("0") else len(ip.lstrip("0").rstrip("0"))
    return len(s.lstrip("0").rstrip("0"))


def extract_entity_groups(text: str) -> list[tuple[str, ...]]:
    return [alts for _, alts in entity_groups_with_kind(text)]


def entity_groups_with_kind(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """(kind, alternatives) of every candidate rare entity of one text (case-sensitive patterns on NFKC text),
    normalised; kind is "name", "code" (letters+digits, CamelCase) or "number" (number with unit/currency; weaker
    evidence -- the gate needs a name/code among its hits). Each group lists the
    alternative keys of one mention, longest first: a capitalized span also yields its suffixes of >= 2 words, so a
    sentence-initial word glued to a name ("Ask Morrowind Fjordline") still matches "morrowind fjordline". A group
    counts at most once when checking."""
    text = unicodedata.normalize("NFKC", str(text))
    out: list[tuple[str, tuple[str, ...]]] = []
    for m in _NAME_RE.findall(text):
        words = normalise_text(_LEADING_WORDS.sub("", m)).split()
        alts = tuple(" ".join(words[i:]) for i in range(len(words) - 1))
        alts = tuple(a for a in alts if len(a) >= ENT_MIN_LEN)
        if alts:
            out.append(("name", alts))
    for m in _CODE_RE.findall(text):
        if len(m) >= ENT_MIN_LEN:
            out.append(("code", (normalise_text(m),)))
    for m in _CAMEL_RE.findall(text):
        if len(m) >= ENT_MIN_LEN:
            out.append(("code", (normalise_text(m),)))
    for m in _NUM_UNIT_RE.findall(text):
        if significant_digits(m) >= ENT_MIN_SIG_DIGITS:
            e = normalise_text(m).replace(" ", "")
            if len(e) >= ENT_MIN_LEN:
                out.append(("number", (e,)))
    for core, suffix in _ZH_ORG_RE.findall(text):
        # no word boundaries in Chinese: the match may start with preceding words ("我们与华星物流有限公司"), so the
        # alternatives are the suffix with the last 8..3 core characters (longest first)
        alts = tuple(core[-k:] + suffix for k in range(min(len(core), ZH_ORG_MAX_CORE), ZH_ORG_MIN_CORE - 1, -1))
        if alts:
            out.append(("name", alts))
    return out


def extract_entities(text: str) -> set[str]:
    """Every key of every group (what the blacklist builder counts)."""
    return {a for grp in extract_entity_groups(text) for a in grp}


def entity_hash(e: str) -> int:
    return _h64("ent:" + e)


def option_hash(name: str) -> str:
    return hashlib.sha1(("opt:" + normalise_text(name)).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- text helpers
def text_segments(value: Any) -> list[str]:
    """Leaf strings (and scalars) of a state/any JSON value, in order. Keys are not included."""
    out: list[str] = []

    def rec(x):
        if isinstance(x, dict):
            for y in x.values():
                rec(y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                rec(y)
        elif x is None or isinstance(x, bool):
            return
        elif isinstance(x, str):
            if x.strip():
                out.append(x)
        else:
            out.append(str(x))
    rec(value)
    return out


def question_segments(q: dict) -> list[str]:
    """Instruction + option descriptions of a question in either schema (``ins``/``crit`` or
    ``instructions``/``criteria``)."""
    ins = q.get("ins", q.get("instructions"))
    crit = q.get("crit", q.get("criteria"))
    segs = text_segments(ins)
    if isinstance(crit, dict):
        segs += text_segments(list(crit.values()))
    elif isinstance(crit, list):
        segs += text_segments(crit)
    return segs


def question_options(q: dict) -> list[str]:
    t = q.get("t", q.get("type"))
    crit = q.get("crit", q.get("criteria"))
    if t == "choice" and isinstance(crit, dict):
        return [str(k) for k in crit]
    return []


def specific_option_set(names: Iterable[str]) -> frozenset[str]:
    return frozenset(option_hash(n) for n in names if normalise_text(n) not in GENERIC_OPTIONS)


# ---------------------------------------------------------------------------------------------- protected sources
@dataclass
class ProtectedDoc:
    source: str                      # public_bench | typed_test | eval_v3:<suite>
    segments: list[str]
    family: str | None = None
    option_sets: list[list[str]] = field(default_factory=list)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_public_bench_docs(folder: Path = JEVBENCH_PUBLIC) -> Iterator[ProtectedDoc]:
    for path in sorted(folder.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("question") or {}
                yield ProtectedDoc(JEV_SOURCE, text_segments(r.get("state")) + question_segments(q),
                                   family=str(r.get("family") or ""), option_sets=[question_options(q)])


def _unsealed_eval_dirs() -> set[str]:
    """eval-v3 folders registered in ``macjev.eval.suites`` as NOT sealed (dev rows, e.g. the template check)."""
    from ..eval.suites import SUITES
    return {n for n, spec in SUITES.items() if not spec.sealed}


def eval_v3_files(root: Path = EVAL_V3) -> list[Path]:
    skip = _unsealed_eval_dirs()
    files = sorted(root.glob("*/rows.jsonl")) + sorted(root.glob("*/goal_done_rows.jsonl"))
    return [p for p in files if p.parent.name not in skip]


def iter_eval_v3_docs(root: Path = EVAL_V3) -> Iterator[ProtectedDoc]:
    for path in eval_v3_files(root):
        suite = path.parent.name if path.name == "rows.jsonl" else f"{path.parent.name}/{path.stem}"
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("question") or {}
                yield ProtectedDoc(f"eval_v3:{suite}", text_segments(r.get("state")) + question_segments(q),
                                   option_sets=[question_options(q)])


def typed_test_available() -> bool:
    try:
        from ..eval import sources as S
        src = S.SOURCES["typed"]
        return S._local_verified(src, src.files[0]) is not None
    except Exception:  # noqa: BLE001
        return False


def iter_typed_test_docs() -> Iterator[ProtectedDoc]:
    """Typed-decisions test rows exactly as the eval builds them; only from the pinned LOCAL download (no network)."""
    if not typed_test_available():
        raise FileNotFoundError("typed-decisions test is not downloaded locally at the pinned revision")
    from ..eval.suites import build_typed_test
    for r in build_typed_test():
        yield ProtectedDoc("typed_test", text_segments(r["state"]) + question_segments(r["question"]),
                           option_sets=[question_options(r["question"])])


# sealed suites of macjev.eval.suites built from pinned downloads (flip only re-orders t4 rows -> no new text)
EXTRA_SEALED_SUITES = ("t4", "apps", "massive51", "ag_news_full", "emotion_full")
ENTITY_EXCLUDED_PREFIX = "sealed:"      # these sources feed gates 1, 2 and 4 only (see build_gates)


def source_feeds_entities(source: str) -> bool:
    """Public real-world test sets (``sealed:*``, registered ``ext:*`` unless registered with ``entities=True``) do
    not feed the entity blacklist: their names are world knowledge, not evidence of imitation."""
    if source.startswith(ENTITY_EXCLUDED_PREFIX):
        return False
    if source.startswith("ext:"):
        src = PROTECTED_SOURCES.get(source)
        return bool(src and src.entities)
    return True
_SKIPPED_SUITES: list[str] = []


class _NoNetwork:
    """Context manager: ``macjev.eval.sources.fetch`` raises, so suite builders can only use local verified files."""

    def __enter__(self):
        from ..eval import sources as S
        self._S, self._orig = S, S.fetch

        def refuse(*a, **k):
            raise FileNotFoundError("contam build never downloads; source not available locally")
        S.fetch = refuse
        return self

    def __exit__(self, *exc):
        self._S.fetch = self._orig
        return False


def iter_sealed_suite_docs(names: Iterable[str] = EXTRA_SEALED_SUITES) -> Iterator[ProtectedDoc]:
    """Other sealed suites registered in ``macjev.eval.suites`` (local downloads only; unavailable -> skipped and
    recorded in the manifest)."""
    from ..eval.suites import SUITES
    for name in names:
        spec = SUITES.get(name)
        if spec is None or not spec.sealed:
            continue
        try:
            with _NoNetwork():
                rows = spec.build()
        except Exception:  # noqa: BLE001 -- not available offline: skip, recorded
            _SKIPPED_SUITES.append(name)
            continue
        for r in rows:
            q = r.get("question") or {}
            yield ProtectedDoc(f"sealed:{name}", text_segments(r.get("state")) + question_segments(q),
                               option_sets=[question_options(q)])


# ---- registered protected sources (test items that arrive later; hashed indices only, like every other source)
def _get_path(obj: Any, path: str) -> list[Any]:
    """Values at a dotted path; ``name[]`` descends into every element of a list (``questions[].options[].key``)."""
    cur = [obj]
    for part in path.split("."):
        many = part.endswith("[]")
        key = part[:-2] if many else part
        nxt = []
        for c in cur:
            if not isinstance(c, dict) or key not in c:
                continue
            v = c[key]
            if many:
                nxt += list(v) if isinstance(v, (list, tuple)) else []
            else:
                nxt.append(v)
        cur = nxt
    return cur


@dataclass(frozen=True)
class JsonlFields:
    """Where the protected text of one jsonl row lives (dotted paths; ``[]`` = every list element).

    ``text``: every string leaf under these paths is protected text (gates 1-3). ``options``: option-name leaves of
    one choice question (a scenario signature per row; ``None`` = none). ``family``: optional family label.
    ``source``: the dataset-name field (checked against ``EXCLUDED_SOURCE_PATTERNS``; matching rows are skipped).
    ``fallback_all_strings``: a row with none of the ``text`` paths contributes every string leaf except
    ``id_keys``. Default = the Decision Index 0.2 export layout (``scripts/export_items.py``)."""
    text: tuple[str, ...] = ("state_text", "state", "questions[].instructions", "questions[].options[].text",
                             "question", "prompt", "input", "context", "passage", "text", "choices")
    options: str | None = None
    family: str | None = None
    source: str | None = "benchmark_name"
    fallback_all_strings: bool = True
    id_keys: tuple[str, ...] = ("id", "request_id", "group_id", "split", "benchmark_id", "benchmark_name", "key",
                                "type", "license", "source")


def _strip_keys(value: Any, keys: frozenset) -> Any:
    if isinstance(value, dict):
        return {k: _strip_keys(v, keys) for k, v in value.items() if k not in keys}
    if isinstance(value, list):
        return [_strip_keys(v, keys) for v in value]
    return value


def jsonl_reader(fields: JsonlFields = JsonlFields()) -> Callable[[Path, str], Iterator[ProtectedDoc]]:
    """Reader for ``add_protected_source``: one ProtectedDoc per jsonl row (rows of excluded datasets skipped and
    counted in ``_EXCLUDED_ROWS``)."""
    def read(path: Path, source: str) -> Iterator[ProtectedDoc]:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if fields.source and any(is_excluded_source(v) for v in _get_path(r, fields.source)):
                    _EXCLUDED_ROWS[source] += 1
                    continue
                segs: list[str] = []
                for fp in fields.text:
                    for v in _get_path(r, fp):
                        segs += question_segments(v) if isinstance(v, dict) and fp == "question" else text_segments(v)
                if not segs and fields.fallback_all_strings:
                    segs = text_segments(_strip_keys(r, frozenset(fields.id_keys)))
                opts = [str(x) for x in _get_path(r, fields.options)] if fields.options else []
                fam = next(iter(_get_path(r, fields.family)), None) if fields.family else None
                yield ProtectedDoc(source, segs, family=str(fam) if fam is not None else None,
                                   option_sets=[opts] if opts else [])
    return read


@dataclass(frozen=True)
class ProtectedSource:
    name: str
    path_glob: str                                  # relative to the project root, or absolute
    reader: Callable[[Path, str], Iterable[ProtectedDoc]]
    entities: bool = False                          # feed the entity blacklist (public test sets: world knowledge)

    def files(self) -> list[Path]:
        g = self.path_glob
        if os.path.isabs(g):
            anchor = Path(g).anchor
            found = sorted(Path(anchor).glob(os.path.relpath(g, anchor)))
        else:
            found = sorted(ROOT.glob(g))
        return [p for p in found if p.is_file() and not is_excluded_source(str(p))]

    def excluded_files(self) -> int:
        g = self.path_glob
        found = sorted(Path(Path(g).anchor).glob(os.path.relpath(g, Path(g).anchor))) if os.path.isabs(g) \
            else sorted(ROOT.glob(g))
        return sum(1 for p in found if p.is_file() and is_excluded_source(str(p)))


PROTECTED_SOURCES: dict[str, ProtectedSource] = {}
_EXCLUDED_ROWS: Counter = Counter()
EXTERNAL_PREFIX = "ext:"


def add_protected_source(path_glob: str | Path, reader: Callable[[Path, str], Iterable[ProtectedDoc]] | None = None,
                         *, name: str | None = None, fields: JsonlFields | None = None,
                         entities: bool = False) -> ProtectedSource:
    """Register a directory of protected test items (read by ``build_gates`` only, hashed only).

    ``path_glob``: e.g. ``"data/external/decision_index_v0.2/export/*.jsonl"`` (relative to the project root, or
    absolute; ``**`` allowed). ``reader(path, source_name)`` yields ``ProtectedDoc``; default = ``jsonl_reader(fields
    or JsonlFields())``. Stored under the neutral name ``ext:<name>`` (default: the glob's first directory below
    ``data/external``). Files/rows of excluded datasets (GPQA, HLE, ...) are never read. At most 16 sources in total
    per build. Re-registering a name replaces it."""
    path_glob = str(path_glob)
    if name is None:
        parts = Path(path_glob).parts
        name = parts[parts.index("external") + 1] if "external" in parts[:-1] else Path(path_glob).parent.name
    name = name if name.startswith(EXTERNAL_PREFIX) else EXTERNAL_PREFIX + name
    if is_excluded_source(name) or is_excluded_source(path_glob):
        raise ValueError("excluded dataset (see EXCLUDED_SOURCE_PATTERNS) cannot be registered")
    src = ProtectedSource(name, path_glob, reader or jsonl_reader(fields or JsonlFields()), entities)
    PROTECTED_SOURCES[name] = src
    return src


def remove_protected_source(name: str) -> None:
    PROTECTED_SOURCES.pop(name if name.startswith(EXTERNAL_PREFIX) else EXTERNAL_PREFIX + name, None)


# Decision Index 0.2 test items (contamination-gate export; never used for training). Until the export exists the
# source is "pending" in the manifest; the next build after it arrives picks it up.
add_protected_source(str(DI_V02_EXPORT.relative_to(ROOT) / "*.jsonl"), name="index_v0.2")


def iter_registered_docs(pending: list[str] | None = None) -> Iterator[ProtectedDoc]:
    for name in sorted(PROTECTED_SOURCES):
        src = PROTECTED_SOURCES[name]
        files = src.files()
        if src.excluded_files():
            _EXCLUDED_ROWS[name + ":files"] += src.excluded_files()
        if not files:
            if pending is not None:
                pending.append(name)
            continue
        for path in files:
            yield from src.reader(path, name)


def registered_input_files() -> list[Path]:
    return [p for name in sorted(PROTECTED_SOURCES) for p in PROTECTED_SOURCES[name].files()]


def protected_input_files() -> list[Path]:
    return sorted(JEVBENCH_PUBLIC.glob("*.jsonl")) + eval_v3_files() + registered_input_files()


def downloaded_input_files() -> dict[str, str]:
    """Pinned download files read while building (typed-decisions test + sealed suites): rel path -> sha256."""
    try:
        from ..eval import sources as S
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for key, info in S.fetched_files().items():
        p = Path(info["path"])
        name = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else key
        out[name] = info["sha256"]
    return out


_PENDING_SOURCES: list[str] = []


def default_protected_docs() -> Iterator[ProtectedDoc]:
    _SKIPPED_SUITES.clear()
    _PENDING_SOURCES.clear()
    _EXCLUDED_ROWS.clear()
    yield from iter_public_bench_docs()
    with _NoNetwork():
        yield from iter_typed_test_docs()
    yield from iter_eval_v3_docs()
    yield from iter_sealed_suite_docs()
    yield from iter_registered_docs(_PENDING_SOURCES)


_REF_SKIPPED: list[str] = []


def reference_builders(roots: Path | Iterable[Path] = REF_ROOTS, file_name: str = "train.jsonl") -> list[Path]:
    """``<root>/<builder>/<file_name>`` of every builder under the roots (sorted), minus excluded datasets."""
    roots = [roots] if isinstance(roots, Path) else list(roots)
    out = []
    for root in roots:
        for path in sorted(root.glob(f"*/{file_name}")):
            if is_excluded_source(path.parent.name):
                _REF_SKIPPED.append(path.parent.name)
                continue
            out.append(path)
    return out


def reference_texts(raw: Path | Iterable[Path] = REF_ROOTS, rows_per_builder: int = REF_ROWS_PER_BUILDER,
                    chars_per_row: int = REF_CHARS_PER_ROW, chars_per_builder: int = REF_CHARS_PER_BUILDER,
                    file_name: str = "train.jsonl", builders: list[str] | None = None) -> Iterator[list[str]]:
    """Capped, deterministic sample of TRAIN rows of every builder under ``raw`` (default: the master-v3 pool and the
    v4 public train sets): rows at evenly spaced byte offsets. Rows whose source is an excluded dataset are skipped."""
    for path in reference_builders(raw, file_name):
        if builders is not None and path.parent.name not in builders:
            continue
        size = path.stat().st_size
        if size == 0:
            continue
        budget = chars_per_builder
        seen: set[int] = set()
        with path.open("rb") as f:
            for k in range(rows_per_builder):
                off = size * k // rows_per_builder
                f.seek(off)
                if off:
                    f.readline()
                pos = f.tell()
                if pos in seen:
                    continue
                seen.add(pos)
                line = f.readline()
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if any(is_excluded_source(v) for v in record_source_names(r)):
                    _REF_SKIPPED.append(f"{path.parent.name}:row")
                    continue
                segs, total = [], 0
                for s in text_segments(r.get("state")) + question_segments(r.get("question") or {}):
                    s = s[: max(0, chars_per_row - total)]
                    if s:
                        segs.append(s)
                        total += len(s)
                budget -= total
                yield segs
                if budget <= 0:
                    break


# ---------------------------------------------------------------------------------------------- per-doc work
def _doc_features(args: tuple[list[str], bool]) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(8-grams, entities, extra) of one doc. Protected doc (``protected``): extra = its unique shingle hashes (for
    the template filter). Reference doc: extra = its unique unit hashes."""
    segments, protected = args
    ng, us = [], []
    for s in segments:
        toks, w = tokenize(s)
        ng.append(np.unique(ngram_windows(toks, w)[2]))
        if not protected:
            us.append(unit_hashes(toks))
    ng_all = np.unique(np.concatenate(ng)) if ng else np.zeros(0, np.uint64)
    if protected:
        extra = np.unique(shingle_hashes("\n".join(segments)))
    else:
        extra = np.unique(np.concatenate(us)) if us else np.zeros(0, np.uint64)
    ents: set[str] = set()
    for s in segments:
        ents |= extract_entities(s)
    return ng_all, sorted(ents), extra


_TEMPLATE_SHINGLES = np.zeros(0, np.uint64)


def _set_template_shingles(arr: np.ndarray) -> None:
    global _TEMPLATE_SHINGLES
    _TEMPLATE_SHINGLES = arr


def drop_template_shingles(sh: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Shingle sequence without template shingles (``template`` sorted), order kept."""
    if not len(template) or not len(sh):
        return sh
    pos = np.minimum(np.searchsorted(template, sh), len(template) - 1)
    return sh[np.asarray(template[pos]) != sh]


def _doc_sigs(segments: list[str]) -> np.ndarray:
    sh = drop_template_shingles(shingle_hashes("\n".join(segments)), _TEMPLATE_SHINGLES)
    return minhash_windows(sh, MH_STRIDE_INDEX)


def _map(fn, items, workers: int, chunksize: int = 16, initializer=None, initargs=()):
    if workers <= 1:
        if initializer is not None:
            initializer(*initargs)
        yield from map(fn, items)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=initargs) as ex:
        yield from ex.map(fn, items, chunksize=chunksize)


# ---------------------------------------------------------------------------------------------- build
def build_gates(out_dir: Path | str = GATES_DIR, *, protected: Iterable[ProtectedDoc] | None = None,
                reference: Iterable[list[str]] | None = None, workers: int = 1, log=print,
                input_files: list[Path] | None = None, vocab_file: Path | str | None = "default") -> dict:
    """Build all four indices into ``out_dir``. Returns the manifest (counts only, no text).

    ``vocab_file``: a tokenizer ``vocab.json`` whose multi-character CJK tokens mark ordinary Chinese vocabulary
    (``"default"`` = the pinned base model's vocabulary when the default reference is used, none otherwise)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    default_inputs = protected is None
    protected = default_protected_docs() if protected is None else protected
    default_reference = reference is None
    _REF_SKIPPED.clear()
    ref_sha = ({str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): _sha256_file(p)
                for p in reference_builders()} if default_reference else {})
    _REF_SKIPPED.clear()
    reference = reference_texts() if reference is None else reference

    # 1) collect unique protected docs, source bits, scenario signatures
    sources: list[str] = []
    src_index: dict[str, int] = {}
    docs: list[list[str]] = []
    doc_bits: list[int] = []
    seen_doc: dict[str, int] = {}
    scen: dict[tuple, int] = {}                  # (mech, names) -> bits
    rows_per_source: Counter = Counter()
    for d in protected:
        if d.source not in src_index:
            if len(sources) >= 16:
                raise ValueError("at most 16 protected sources")
            src_index[d.source] = len(sources)
            sources.append(d.source)
        bit = 1 << src_index[d.source]
        rows_per_source[d.source] += 1
        key = hashlib.sha1("\x1e".join(d.segments).encode()).hexdigest()
        if key in seen_doc:
            doc_bits[seen_doc[key]] |= bit
        else:
            seen_doc[key] = len(docs)
            docs.append(list(d.segments))
            doc_bits.append(bit)
        mech = mech_hash(d.family) if d.source == JEV_SOURCE else "eval"
        for names in d.option_sets:
            s = specific_option_set(names)
            if len(s) >= SCENARIO_MIN_SHARED:
                k = (mech, tuple(sorted(s)))
                scen[k] = scen.get(k, 0) | bit
    jev_bit = (1 << src_index[JEV_SOURCE]) if JEV_SOURCE in src_index else 0
    log(f"[contam] protected rows {sum(rows_per_source.values())}, unique docs {len(docs)}, "
        f"sources {len(sources)}  ({time.time() - t0:.0f}s)")

    # 2) reference sample (8-grams + entity counts + unit document frequencies)
    ref_ng_parts: list[np.ndarray] = []
    ref_unit_parts: list[np.ndarray] = []
    ref_ent: Counter = Counter()
    n_ref = 0
    ref_list = list(reference)
    for ng, ents, units in _map(_doc_features, [(segs, False) for segs in ref_list], workers):
        ref_ng_parts.append(ng)
        ref_unit_parts.append(units)
        ref_ent.update(ents)
        n_ref += 1
    ref_ng = np.unique(np.concatenate(ref_ng_parts)) if ref_ng_parts else np.zeros(0, np.uint64)
    if ref_unit_parts:
        ref_unit_hash, ref_unit_df = np.unique(np.concatenate(ref_unit_parts), return_counts=True)
    else:
        ref_unit_hash, ref_unit_df = np.zeros(0, np.uint64), np.zeros(0, np.int64)
    ref_unit_df = np.minimum(ref_unit_df, np.iinfo(np.uint16).max).astype(np.uint16)
    # ordinary Chinese words: the multi-character CJK tokens of the base model's tokenizer vocabulary (hashed); used to
    # segment CJK runs so that only unknown character sequences (names, rare terms) count as specific
    vocab_path = (VOCAB_FILE if default_reference else None) if vocab_file == "default" else vocab_file
    vocab_words = vocab_cjk_words(vocab_path) if vocab_path else np.zeros(0, np.uint64)
    np.save(out_dir / "vocab_cjk_hash.npy", vocab_words)
    np.save(out_dir / "ref_unit_hash.npy", ref_unit_hash)
    np.save(out_dir / "ref_unit_df.npy", ref_unit_df)
    del ref_ng_parts, ref_unit_parts, ref_list
    log(f"[contam] reference rows {n_ref}, reference 8-grams {len(ref_ng)}  ({time.time() - t0:.0f}s)")

    # 3) protected features
    ng_parts, ng_bit_parts = [], []
    sh_parts: list[np.ndarray] = []
    ent_bits: dict[str, int] = defaultdict(int)
    ent_df: Counter = Counter()
    # public real-world datasets (sealed:*) are protected against copying (gates 1-2); their named entities are world
    # knowledge (teams, companies, people), not evidence of imitation -> not in the entity blacklist
    no_ent_mask = sum(1 << i for i, src in enumerate(sources) if not source_feeds_entities(src))
    for (ng, ents, shu), bits in zip(_map(_doc_features, [(segs, True) for segs in docs], workers, 4), doc_bits):
        ng_parts.append(ng)
        ng_bit_parts.append(np.full(len(ng), bits, np.uint16))
        if not (bits & jev_bit):                         # template filter: our own suites only (never public)
            sh_parts.append(shu)
        ebits = bits & ~no_ent_mask
        if ebits:
            for e in ents:
                ent_bits[e] |= ebits
                ent_df[e] += 1
    # template shingles: in > NGRAM_MAX_DF of our own protected docs (shared prompt/instruction text)
    if sh_parts:
        u, c = np.unique(np.concatenate(sh_parts), return_counts=True)
        template_sh = u[c > NGRAM_MAX_DF]
    else:
        template_sh = np.zeros(0, np.uint64)
    del sh_parts
    np.save(out_dir / "minhash_template.npy", template_sh)
    sig_parts, sig_bit_parts = [], []
    for sigs, bits in zip(_map(_doc_sigs, docs, workers, 4, _set_template_shingles, (template_sh,)), doc_bits):
        if len(sigs):
            sig_parts.append(sigs)
            sig_bit_parts.append(np.full(len(sigs), bits, np.uint16))
    _set_template_shingles(np.zeros(0, np.uint64))
    log(f"[contam] protected features done  ({time.time() - t0:.0f}s)")

    # 4) 8-gram index
    all_ng = np.concatenate(ng_parts) if ng_parts else np.zeros(0, np.uint64)
    all_bits = np.concatenate(ng_bit_parts) if ng_bit_parts else np.zeros(0, np.uint16)
    del ng_parts, ng_bit_parts
    order = np.argsort(all_ng, kind="stable")
    all_ng, all_bits = all_ng[order], all_bits[order]
    uniq, first, df = np.unique(all_ng, return_index=True, return_counts=True)
    bits = np.bitwise_or.reduceat(all_bits, first) if len(first) else np.zeros(0, np.uint16)
    in_ref = np.isin(uniq, ref_ng, assume_unique=True)
    is_jev = (bits & np.uint16(jev_bit)) != 0 if jev_bit else np.zeros(len(uniq), bool)
    templ = (df > NGRAM_MAX_DF) & ~is_jev
    keep = ~in_ref & ~templ
    ng_stats = {"protected_unique": int(len(uniq)), "dropped_in_reference": int(in_ref.sum()),
                "dropped_template_df": int((templ & ~in_ref).sum()), "kept": int(keep.sum())}
    ng_hash, ng_src = uniq[keep], bits[keep]
    # windows left out on purpose (1 = in the generic reference, 2 = shared template/corpus text of our own suites,
    # 3 = both): hashed, for calibration (a planted copy of shared text is not item content) and diagnostics
    dropped_hash = uniq[~keep]
    dropped_why = (in_ref[~keep].astype(np.uint8) | (templ[~keep].astype(np.uint8) << np.uint8(1)))
    del all_ng, all_bits, uniq, first, df, bits
    np.save(out_dir / "ngram8_hash.npy", ng_hash)
    np.save(out_dir / "ngram8_src.npy", ng_src)
    np.save(out_dir / "ngram8_dropped_hash.npy", dropped_hash)
    np.save(out_dir / "ngram8_dropped_why.npy", dropped_why)
    ng_per_source = {s: int(((ng_src >> np.uint16(i)) & np.uint16(1)).sum()) for i, s in enumerate(sources)}
    log(f"[contam] 8-gram index {len(ng_hash)}  ({time.time() - t0:.0f}s)")

    # 5) MinHash + LSH
    if sig_parts:
        sigs = np.vstack(sig_parts)
        sbits = np.concatenate(sig_bit_parts)
        view = np.ascontiguousarray(sigs).view(np.dtype((np.void, sigs.dtype.itemsize * NUM_PERM))).ravel()
        _, first_idx, inv = np.unique(view, return_index=True, return_inverse=True)
        ubits = np.zeros(len(first_idx), np.uint16)
        np.bitwise_or.at(ubits, inv.ravel(), sbits)
        sigs = sigs[first_idx]
        sbits = ubits
    else:
        sigs = np.zeros((0, NUM_PERM), np.uint32)
        sbits = np.zeros(0, np.uint16)
    keys = _band_keys(sigs) if len(sigs) else np.zeros((BANDS, 0), np.uint64)
    order = np.argsort(keys, axis=1, kind="stable")
    lsh_keys = np.take_along_axis(keys, order, axis=1)
    np.save(out_dir / "minhash_sig.npy", sigs)
    np.save(out_dir / "minhash_src.npy", sbits)
    np.save(out_dir / "lsh_keys.npy", lsh_keys)
    np.save(out_dir / "lsh_ids.npy", order.astype(np.uint32))
    mh_per_source = {s: int(((sbits >> np.uint16(i)) & np.uint16(1)).sum()) for i, s in enumerate(sources)}
    log(f"[contam] minhash windows {len(sigs)}  ({time.time() - t0:.0f}s)")

    # 6) rare entities
    ent_rows = []
    ent_candidates = len(ent_bits)
    ent_generic = 0

    def word_df(word_toks: list[str]) -> int:
        hs = np.fromiter((unit_hash(t) for t in word_toks), dtype=np.uint64, count=len(word_toks))
        pos = np.minimum(np.searchsorted(ref_unit_hash, hs), max(len(ref_unit_hash) - 1, 0))
        if not len(ref_unit_hash):
            return 0
        found = ref_unit_hash[pos] == hs
        return int(np.where(found, ref_unit_df[pos], 0).min()) if len(hs) else 0

    for e, b in ent_bits.items():
        if ref_ent.get(e, 0) > ENT_REF_MAX:
            continue
        if not (b & jev_bit) and ent_df[e] > ENT_MAX_DF:
            continue
        if " " in e:                                         # multi-word name: needs one rare word
            toks = tokenize(e)[0]
            if toks and word_df(toks) > ENT_WORD_RARE_DF:
                ent_generic += 1
                continue
        ent_rows.append((entity_hash(e), b))
    ent_rows.sort()
    ent_hash = np.array([h for h, _ in ent_rows], dtype=np.uint64)
    ent_src = np.array([b for _, b in ent_rows], dtype=np.uint16)
    if len(ent_hash) > 1:                                   # merge (vanishingly rare) hash collisions
        u, f_idx = np.unique(ent_hash, return_index=True)
        ent_src = np.bitwise_or.reduceat(ent_src, f_idx)
        ent_hash = u
    np.save(out_dir / "entity_hash.npy", ent_hash)
    np.save(out_dir / "entity_src.npy", ent_src)
    ent_per_source = {s: int(((ent_src >> np.uint16(i)) & np.uint16(1)).sum()) for i, s in enumerate(sources)}

    # 7) scenario signatures
    scen_rows = [{"mech": m, "names": list(n), "src": b} for (m, n), b in sorted(scen.items())]
    (out_dir / "scenario.json").write_text(json.dumps(scen_rows, sort_keys=True, separators=(",", ":")) + "\n")
    scen_per_source = {s: sum(1 for r in scen_rows if r["src"] >> i & 1) for i, s in enumerate(sources)}

    files = input_files if input_files is not None else (protected_input_files() if default_inputs else [])
    input_sha = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name: _sha256_file(p) for p in files}
    if default_inputs and input_files is None:
        input_sha.update(downloaded_input_files())
    if vocab_path:
        vp = Path(vocab_path)
        input_sha[str(vp.relative_to(ROOT)) if vp.is_relative_to(ROOT) else vp.name] = _sha256_file(vp)
    index_files = ("ngram8_hash.npy", "ngram8_src.npy", "ngram8_dropped_hash.npy", "ngram8_dropped_why.npy",
                   "vocab_cjk_hash.npy",
                   "minhash_sig.npy", "minhash_src.npy", "minhash_template.npy", "lsh_keys.npy",
                   "lsh_ids.npy", "entity_hash.npy", "entity_src.npy", "ref_unit_hash.npy", "ref_unit_df.npy",
                   "scenario.json")
    manifest = {
        "version": CONTAM_VERSION,
        "note": "derived, hashed indices only; no protected text is stored",
        "sources": sources,
        "rows_per_source": {s: rows_per_source[s] for s in sources},
        "unique_docs": len(docs),
        "reference_rows": n_ref,
        "params": {"ngram_units_half": NGRAM_UNITS, "shingle_units_half": SHINGLE_UNITS, "num_perm": NUM_PERM,
                   "bands": BANDS, "rows": ROWS, "mh_chunk": MH_CHUNK, "mh_stride_index": MH_STRIDE_INDEX,
                   "mh_stride_query": MH_STRIDE_QUERY, "mh_min_shingles": MH_MIN_SHINGLES,
                   "minhash_gate": MINHASH_GATE, "entity_gate": ENTITY_GATE, "ent_ref_max": ENT_REF_MAX,
                   "ent_max_df": ENT_MAX_DF, "scenario_gate": SCENARIO_GATE,
                   "scenario_min_shared": SCENARIO_MIN_SHARED, "ngram_max_df": NGRAM_MAX_DF,
                   "vocab_max_chars": VOCAB_MAX_CHARS, "ref_rows_per_builder": REF_ROWS_PER_BUILDER, "ref_chars_per_row": REF_CHARS_PER_ROW,
                   "ref_chars_per_builder": REF_CHARS_PER_BUILDER, "perm_seed": PERM_SEED,
                   "ngram_long_units_half": NGRAM_LONG_UNITS, "ngram_rare_df": NGRAM_RARE_DF,
                   "ngram_min_specific_spans": NGRAM_MIN_SPECIFIC_SPANS, "ngram_min_any_spans": NGRAM_MIN_ANY_SPANS,
                   "ent_min_sig_digits": ENT_MIN_SIG_DIGITS,
                   "ent_word_rare_df": ENT_WORD_RARE_DF, "ent_min_non_numeric": ENT_MIN_NON_NUMERIC,
                   "zh_org_core": [ZH_ORG_MIN_CORE, ZH_ORG_MAX_CORE],
                   "entity_excluded_prefix": ENTITY_EXCLUDED_PREFIX,
                   "entity_excluded_sources": [x for x in sources if not source_feeds_entities(x)],
                   "excluded_source_patterns": dict(sorted(EXCLUDED_SOURCE_PATTERNS.items())),
                   "generic_options_sha1": hashlib.sha1(",".join(sorted(GENERIC_OPTIONS)).encode()).hexdigest()[:16],
                   "hash": "sha1[:8] big-endian uint64 of the space-joined normalised window"},
        "ngram8": {**ng_stats, "per_source": ng_per_source},
        "minhash": {"windows": int(len(sigs)), "template_shingles": int(len(template_sh)),
                    "per_source": mh_per_source},
        "entity": {"candidates": ent_candidates, "blacklisted": int(len(ent_hash)), "dropped_generic_name": ent_generic,
                   "per_source": ent_per_source},
        "scenario": {"signatures": len(scen_rows), "per_source": scen_per_source},
        "reference_units": int(len(ref_unit_hash)),
        "vocab_cjk_words": int(len(vocab_words)),
        "vocab_file": (str(Path(vocab_path).relative_to(ROOT)) if Path(vocab_path).is_relative_to(ROOT)
                       else Path(vocab_path).name) if vocab_path else None,
        "reference_builders": ([f"{p.parent.parent.name}/{p.parent.name}" for p in reference_builders()]
                               if default_reference else "custom"),
        "reference_skipped_excluded": len(_REF_SKIPPED),
        "reference_input_sha256": ref_sha,
        "skipped_suites": sorted(set(_SKIPPED_SUITES)) if default_inputs else [],
        "registered_sources": {n: PROTECTED_SOURCES[n].path_glob for n in sorted(PROTECTED_SOURCES)}
        if default_inputs else {},
        "pending_sources": sorted(set(_PENDING_SOURCES)) if default_inputs else [],
        "excluded_rows": dict(sorted(_EXCLUDED_ROWS.items())) if default_inputs else {},
        "input_sha256": input_sha,
        "index_sha256": {f: _sha256_file(out_dir / f) for f in index_files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    _CACHE.pop(str(out_dir.resolve()), None)

    # 8) self-recall on a deterministic sample of protected docs (counts only) -> separate log file
    g = load_gates(out_dir)
    recall: dict[str, Counter] = {s: Counter() for s in sources}
    by_src: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(doc_bits):
        for j, s in enumerate(sources):
            if b >> j & 1:
                by_src[s].append(i)
    for s, idx in by_src.items():
        idx = sorted(idx, key=lambda i: hashlib.sha1(f"{s}:{i}".encode()).hexdigest())[:50]
        for i in idx:
            res = g.check_segments(docs[i])
            recall[s]["n"] += 1
            for r in res["reasons"]:
                recall[s][r] += 1
            recall[s]["any"] += bool(res["reasons"])
    build_log = {"seconds": round(time.time() - t0, 1), "self_recall": {s: dict(c) for s, c in recall.items()}}
    (out_dir / "build_log.json").write_text(json.dumps(build_log, indent=1, sort_keys=True) + "\n")
    log(f"[contam] done in {time.time() - t0:.0f}s")
    return manifest


# ---------------------------------------------------------------------------------------------- load / check
class Gates:
    def __init__(self, folder: Path | str = GATES_DIR, mmap: bool = True):
        folder = Path(folder)
        mp = "r" if mmap else None
        if not (folder / "manifest.json").exists():
            raise FileNotFoundError(f"contamination gates not built under {folder} (run `contam build`)")
        self.folder = folder
        self.manifest = json.loads((folder / "manifest.json").read_text())
        self.sources: list[str] = self.manifest["sources"]
        self.ng_hash = np.load(folder / "ngram8_hash.npy", mmap_mode=mp)
        self.ng_src = np.load(folder / "ngram8_src.npy", mmap_mode=mp)
        self.mh_sig = np.load(folder / "minhash_sig.npy", mmap_mode=mp)
        self.mh_src = np.load(folder / "minhash_src.npy", mmap_mode=mp)
        self.mh_template = np.load(folder / "minhash_template.npy")
        self.lsh_keys = np.load(folder / "lsh_keys.npy", mmap_mode=mp)
        self.lsh_ids = np.load(folder / "lsh_ids.npy", mmap_mode=mp)
        self.ent_hash = np.load(folder / "entity_hash.npy", mmap_mode=mp)
        self.ent_src = np.load(folder / "entity_src.npy", mmap_mode=mp)
        self.ref_unit_hash = np.load(folder / "ref_unit_hash.npy", mmap_mode=mp)
        self.ref_unit_df = np.load(folder / "ref_unit_df.npy", mmap_mode=mp)
        vh = folder / "vocab_cjk_hash.npy"
        self.vocab_cjk = np.load(vh) if vh.exists() else np.zeros(0, np.uint64)
        dh = folder / "ngram8_dropped_hash.npy"
        self.ng_dropped = np.load(dh, mmap_mode=mp) if dh.exists() else np.zeros(0, np.uint64)
        self.fingerprint = _fingerprint((folder / "manifest.json").read_bytes())
        scen = json.loads((folder / "scenario.json").read_text())
        self.scen = [(r["mech"], frozenset(r["names"]), int(r["src"])) for r in scen]
        self.scen_by_name: dict[str, list[int]] = defaultdict(list)
        for i, (_, names, _) in enumerate(self.scen):
            for n in names:
                self.scen_by_name[n].append(i)

    # -- helpers
    def _src_names(self, bits: int) -> list[str]:
        return [s for i, s in enumerate(self.sources) if bits >> i & 1]

    @staticmethod
    def _lookup(sorted_arr: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Indices into ``sorted_arr`` of the query values present (-1 when absent)."""
        if not len(q) or not len(sorted_arr):
            return np.full(len(q), -1, np.int64)
        pos = np.searchsorted(sorted_arr, q)
        pos = np.minimum(pos, len(sorted_arr) - 1)
        found = np.asarray(sorted_arr[pos]) == q
        return np.where(found, pos, -1)

    # -- gate 1
    def unit_df(self, units: list[str]) -> np.ndarray:
        """Reference document frequency of each unit (0 = never seen in the reference sample)."""
        if not units:
            return np.zeros(0, np.int64)
        hs = np.fromiter((unit_hash(u) for u in units), dtype=np.uint64, count=len(units))
        idx = self._lookup(self.ref_unit_hash, hs)
        df = np.asarray(self.ref_unit_df[np.maximum(idx, 0)], dtype=np.int64) if len(self.ref_unit_df) else \
            np.zeros(len(hs), np.int64)
        return np.where(idx >= 0, df, 0)

    def cjk_unknown_pairs(self, run: list[str]) -> list[str]:
        """Forward maximum-match segmentation of a CJK character run with the vocabulary words; returns the bigrams of
        ADJACENT characters left over as single characters (an unknown sequence: invented name, rare term). Without a
        vocabulary every bigram of the run is returned."""
        if not len(self.vocab_cjk):
            return [run[i] + run[i + 1] for i in range(len(run) - 1)]
        n = len(run)
        single = []
        i = 0
        while i < n:
            for L in range(min(VOCAB_MAX_CHARS, n - i), 1, -1):
                h = np.uint64(vocab_word_hash("".join(run[i:i + L])))
                j = int(np.searchsorted(self.vocab_cjk, h))
                if j < len(self.vocab_cjk) and self.vocab_cjk[j] == h:
                    i += L
                    break
            else:
                single.append(i)
                i += 1
        return [run[a] + run[a + 1] for a, b in zip(single, single[1:]) if b == a + 1]

    def is_specific(self, toks: list[str]) -> bool:
        """A token run is SPECIFIC when it holds a rare unit (reference DF <= ``NGRAM_RARE_DF``): a rare word (name,
        code, unusual number or term), a rare lone CJK character, or a rare bigram of two adjacent CJK characters that
        vocabulary segmentation leaves unexplained (``cjk_unknown_pairs``; the seam between two ordinary words is
        never a unit, which would make almost every Chinese window "specific")."""
        words: list[str] = []
        runs: list[list[str]] = []
        run: list[str] = []
        for t in toks:
            if len(t) == 1 and _CJK_RE.match(t):
                run.append(t)
            else:
                if run:
                    runs.append(run)
                    run = []
                words.append(t)
        if run:
            runs.append(run)
        units = list(words)
        for r in runs:
            units += r if len(r) == 1 else self.cjk_unknown_pairs(r)
        return bool(len(units) and (self.unit_df(units) <= NGRAM_RARE_DF).any())

    def ngram_spans(self, segments: list[str]) -> tuple[list[dict], int, int]:
        """Matched spans (distinct by text) as ``{"units", "specific"}`` dicts, the number of matched windows and
        the OR of their source bits. Span text is never returned."""
        spans: dict[str, dict] = {}
        n_win, bits = 0, 0
        for seg in segments:
            toks, w = tokenize(seg)
            starts, ends, hs = ngram_windows(toks, w)
            if not len(hs):
                continue
            idx = self._lookup(self.ng_hash, hs)
            m = idx >= 0
            if not m.any():
                continue
            n_win += int(m.sum())
            bits |= int(np.bitwise_or.reduce(np.asarray(self.ng_src[idx[m]])))
            runs: list[list[int]] = []
            for a, b in zip(starts[m].tolist(), ends[m].tolist()):
                if runs and a <= runs[-1][1]:
                    runs[-1][1] = max(runs[-1][1], b)
                else:
                    runs.append([a, b])
            for a, b in runs:
                key = " ".join(toks[a:b])
                if key in spans:
                    continue
                spans[key] = {"units": int(w[a:b].sum()), "specific": self.is_specific(toks[a:b])}
        return list(spans.values()), n_win, bits

    def ngram_hits(self, segments: list[str]) -> dict | None:
        spans, n_win, bits = self.ngram_spans(segments)
        if not spans:
            return None
        longest = max(sp["units"] for sp in spans)
        specific = sum(sp["specific"] for sp in spans)
        fired = (longest >= NGRAM_LONG_UNITS or specific >= NGRAM_MIN_SPECIFIC_SPANS
                 or len(spans) >= NGRAM_MIN_ANY_SPANS)
        return {"gate": "ngram8", "fired": bool(fired), "count": len(spans), "specific_spans": specific,
                "longest_units": longest, "windows": n_win, "sources": self._src_names(bits)}

    # -- gate 2
    def minhash_best(self, segments: list[str]) -> tuple[float, int]:
        if not len(self.mh_sig):
            return 0.0, 0
        sh = drop_template_shingles(shingle_hashes("\n".join(segments)), self.mh_template)
        sigs = minhash_windows(sh, MH_STRIDE_QUERY)
        if not len(sigs):
            return 0.0, 0
        qkeys = _band_keys(sigs)                                 # (BANDS, m)
        n_idx = self.lsh_keys.shape[1]
        los, lens = [], []
        for b in range(BANDS):
            row = self.lsh_keys[b]
            lo = np.searchsorted(row, qkeys[b], side="left")
            hi = np.searchsorted(row, qkeys[b], side="right")
            los.append(lo + b * n_idx)
            lens.append(hi - lo)
        lo, ln = np.concatenate(los), np.concatenate(lens)
        ok = ln > 0
        if not ok.any():
            return 0.0, 0
        lo, ln = lo[ok], ln[ok]
        flat = np.repeat(lo - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln) + np.arange(int(ln.sum()))
        ids = np.unique(np.asarray(self.lsh_ids.reshape(-1)[flat], dtype=np.int64))
        cs = np.asarray(self.mh_sig[ids])                        # (c, P)
        est = (sigs[:, None, :] == cs[None, :, :]).mean(axis=2)  # (m, c)
        best_per_c = est.max(axis=0)
        best = float(best_per_c.max())
        hit = best_per_c >= MINHASH_GATE
        bits = int(np.bitwise_or.reduce(np.asarray(self.mh_src[ids[hit]]))) if hit.any() else 0
        return best, bits

    # -- gate 3
    def entity_hits(self, segments: list[str]) -> tuple[int, int, int]:
        """Distinct blacklisted entities (per mention the longest matching key, then distinct keys), how many of them
        are names/codes (not numbers), and the OR of their source bits."""
        groups = {g for s in segments for g in entity_groups_with_kind(s)}
        if not groups or not len(self.ent_hash):
            return 0, 0, 0
        keys = sorted({a for _, grp in groups for a in grp})
        hq = np.fromiter((entity_hash(k) for k in keys), dtype=np.uint64, count=len(keys))
        idx = self._lookup(self.ent_hash, hq)
        found = {k: int(i) for k, i in zip(keys, idx.tolist()) if i >= 0}
        matched: dict[int, bool] = {}
        for kind, grp in groups:
            for a in grp:                                         # longest first
                if a in found:
                    matched[found[a]] = matched.get(found[a], False) or kind != "number"
                    break
        if not matched:
            return 0, 0, 0
        bits = int(np.bitwise_or.reduce(np.asarray(self.ent_src[sorted(matched)])))
        return len(matched), sum(matched.values()), bits

    # -- gate 4
    def scenario_hits(self, option_sets: list[list[str]], family: str | None) -> list[dict]:
        mech = mech_hash(family)
        out, seen = [], set()
        for names in option_sets:
            s = specific_option_set(names)
            if len(s) < SCENARIO_MIN_SHARED:
                continue
            counts: Counter = Counter()
            for n in s:
                counts.update(self.scen_by_name.get(n, ()))
            for i, shared in counts.items():
                if shared < SCENARIO_MIN_SHARED or i in seen:
                    continue
                m, names_i, bits = self.scen[i]
                jac = shared / len(s | names_i)
                if jac >= SCENARIO_GATE:
                    seen.add(i)
                    out.append({"gate": "scenario", "fired": True, "jaccard": round(jac, 3), "shared": shared,
                                "same_mechanism": bool(mech) and m == mech, "sources": self._src_names(bits)})
        return out

    # -- combined
    def check_segments(self, segments: list[str], option_sets: list[list[str]] | None = None,
                       family: str | None = None) -> dict:
        segments = [s for s in segments if s and s.strip()]
        hits: list[dict] = []
        ng = self.ngram_hits(segments)
        if ng:
            hits.append(ng)
        best, bits = self.minhash_best(segments)
        if best >= MINHASH_GATE:
            hits.append({"gate": "minhash", "fired": True, "jaccard": round(best, 3),
                         "sources": self._src_names(bits)})
        n, n_named, bits = self.entity_hits(segments)
        if n:
            hits.append({"gate": "entity", "fired": n >= ENTITY_GATE and n_named >= ENT_MIN_NON_NUMERIC, "count": n,
                         "named": n_named, "sources": self._src_names(bits)})
        if option_sets:
            hits += self.scenario_hits(option_sets, family)
        reasons = sorted({h["gate"] for h in hits if h["fired"]})
        return {"drop": bool(reasons), "reasons": reasons, "hits": hits}


_CACHE: dict[str, Gates] = {}


def load_gates(folder: Path | str = GATES_DIR) -> Gates:
    key = str(Path(folder).resolve())
    if key not in _CACHE:
        _CACHE[key] = Gates(folder)
    return _CACHE[key]


def check_settings() -> dict:
    """Every setting that changes a verdict at CHECK time (the build-time ones are in the manifest)."""
    return {"version": CONTAM_VERSION, "ngram_long_units": NGRAM_LONG_UNITS, "ngram_rare_df": NGRAM_RARE_DF,
            "ngram_min_specific_spans": NGRAM_MIN_SPECIFIC_SPANS, "ngram_min_any_spans": NGRAM_MIN_ANY_SPANS,
            "ngram_units": NGRAM_UNITS, "shingle_units": SHINGLE_UNITS, "minhash_gate": MINHASH_GATE,
            "mh_stride_query": MH_STRIDE_QUERY, "mh_min_shingles": MH_MIN_SHINGLES, "entity_gate": ENTITY_GATE,
            "ent_min_non_numeric": ENT_MIN_NON_NUMERIC, "ent_min_len": ENT_MIN_LEN,
            "ent_min_sig_digits": ENT_MIN_SIG_DIGITS, "zh_org_core": [ZH_ORG_MIN_CORE, ZH_ORG_MAX_CORE],
            "scenario_gate": SCENARIO_GATE, "scenario_min_shared": SCENARIO_MIN_SHARED,
            "generic_options": sorted(GENERIC_OPTIONS), "source_fields": list(SOURCE_FIELDS),
            "excluded_sources": dict(sorted(EXCLUDED_SOURCE_PATTERNS.items()))}


def _fingerprint(manifest_bytes: bytes) -> str:
    h = hashlib.sha256(manifest_bytes)
    h.update(json.dumps(check_settings(), sort_keys=True, ensure_ascii=True).encode())
    return h.hexdigest()[:16]


def gates_fingerprint(folder: Path | str = GATES_DIR) -> str:
    """Cache key for verdicts: sha256 of the manifest (every build parameter + the sha256 of every index file) and of
    the check-time settings (``check_settings()``: thresholds, source exclusion list). Changes on any rebuild that
    changes an index or a setting, and on any threshold change without a rebuild. ``"no-gates"`` when not built."""
    mf = Path(folder) / "manifest.json"
    return _fingerprint(mf.read_bytes()) if mf.exists() else "no-gates"


def check_text(text: str, gates: Gates | None = None) -> list[dict]:
    """Hits of one text on gates 1-3 (``fired`` marks a met threshold; the entity gate counts within this text)."""
    g = gates or load_gates()
    return g.check_segments([text])["hits"]


def _as_dict(obj: Any) -> dict:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return obj.to_json() if hasattr(obj, "to_json") else dataclasses.asdict(obj)
    if isinstance(obj, str):
        return json.loads(obj)
    return dict(obj)


def item_parts(obj: Any, text: str | None = None) -> tuple[str, list[str], list[list[str]], str | None]:
    """(id, text segments, option-name sets, family) of a hardfam Item / Item JSON / schema record / {"text": ...}."""
    d = _as_dict(obj)
    segs: list[str] = []
    opts: list[list[str]] = []
    family = d.get("family") or (d.get("meta") or {}).get("family")
    if "blueprint" in d or "questions" in d:                                  # Item JSON
        bp = d.get("blueprint") or {}
        for f in bp.get("facts") or []:
            segs.append(f.get("statement") or "")
            segs += [str(v) for v in f.get("values") or []]
        segs += text_segments(bp.get("code_text"))
        segs += text_segments(bp.get("style_notes"))
        for q in d.get("questions") or []:
            segs += question_segments(q)
            opts.append(question_options(q))
        ident = str(d.get("item_id", ""))
    else:                                                                     # record or bare text holder
        q = d.get("question") or {}
        if q:
            segs += question_segments(q)
            opts.append(question_options(q))
        ident = str(d.get("id", d.get("item_id", "")))
    for k in ("state", "text"):
        if k in d:
            segs += text_segments(d[k])
    if text:
        segs.append(text)
    return ident, [s for s in segs if s and s.strip()], [o for o in opts if o], family


def check_item(obj: Any, text: str | None = None, gates: Gates | None = None) -> dict:
    """All four gates on one item (``Item``, ``Item.to_json()``, a schema record, or JSON of either).

    ``text`` is the realized narrative when it is not already inside ``obj`` (``state``/``text`` keys).
    Returns ``{"id", "drop", "reasons", "hits"}``; the entity gate counts distinct hits across the whole item. A record
    whose source/dataset field names an excluded dataset (GPQA, HLE, ...) is dropped with reason ``source``."""
    g = gates or load_gates()
    d = _as_dict(obj)
    ident, segs, opts, family = item_parts(d, text)
    res = g.check_segments(segs, opts, family)
    excl = sorted({lab for lab in map(excluded_source, record_source_names(d)) if lab})
    if excl:
        res["hits"].append({"gate": "source", "fired": True, "excluded": excl, "sources": []})
        res["reasons"] = sorted(set(res["reasons"]) | {"source"})
        res["drop"] = True
    return {"id": ident, **res}


def check_item_text(item: Any, text: str | None) -> list[str]:
    """Pipeline contract (``macjev.hardfam.pipeline``): fired gate names for an item + its realized text; [] = pass."""
    return check_item(item, text)["reasons"]


def _check_chunk(args: tuple[str, list[Any], list[str | None]]) -> list[dict]:
    folder, objs, texts = args
    g = load_gates(folder)
    return [check_item(o, t, g) for o, t in zip(objs, texts)]


def check_many(objs: Iterable[Any], texts: Iterable[str | None] | None = None, *, workers: int = 1,
               folder: Path | str = GATES_DIR, gates: Gates | None = None, chunk: int = 256) -> list[dict]:
    """``check_item`` over many objects, optionally in ``workers`` processes (results in input order)."""
    objs = list(objs)
    texts = list(texts) if texts is not None else [None] * len(objs)
    if workers <= 1 or len(objs) < 2 * chunk:
        g = gates or load_gates(folder)
        return [check_item(o, t, g) for o, t in zip(objs, texts)]
    folder = str(gates.folder if gates is not None else folder)
    jobs = [(folder, objs[i:i + chunk], texts[i:i + chunk]) for i in range(0, len(objs), chunk)]
    out: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_check_chunk, jobs):
            out.extend(res)
    return out


def check_batch(objs: Iterable[Any], gates: Gates | None = None, texts: Iterable[str | None] | None = None, *,
                workers: int = 1) -> dict:
    """Counts-only report over many items/records (optionally parallel)."""
    g = gates or load_gates()
    t0 = time.time()
    results = check_many(objs, texts, workers=workers, gates=g)
    n = dropped = 0
    by_gate: Counter = Counter()
    by_source: Counter = Counter()
    fired_pairs: Counter = Counter()
    dropped_ids: list[dict] = []
    for r in results:
        n += 1
        if r["drop"]:
            dropped += 1
            dropped_ids.append({"id": r["id"], "reasons": r["reasons"]})
        for gname in r["reasons"]:
            by_gate[gname] += 1
        for h in r["hits"]:
            if h["fired"]:
                for s in h["sources"]:
                    by_source[s] += 1
                    fired_pairs[f"{h['gate']}|{s}"] += 1
        by_gate["_entity_single_hit"] += sum(1 for h in r["hits"] if h["gate"] == "entity" and not h["fired"])
        by_gate["_ngram_below_threshold"] += sum(1 for h in r["hits"] if h["gate"] == "ngram8" and not h["fired"])
    return {"n": n, "dropped": dropped, "drop_rate": round(dropped / n, 5) if n else 0.0,
            "by_gate": dict(sorted(by_gate.items())), "by_source": dict(sorted(by_source.items())),
            "by_gate_source": dict(sorted(fired_pairs.items())), "dropped_ids": dropped_ids,
            "seconds": round(time.time() - t0, 2), "gates_version": g.manifest.get("version"),
            "gates_fingerprint": g.fingerprint}


# ---------------------------------------------------------------------------------------------- calibration text
# Synthetic teacher-style narratives for calibrating the gates (false-positive side). Written for this module:
# ordinary policy / email / ticket / table prose in English and Chinese with invented organisations and people.
# Nothing here is derived from any benchmark or evaluation item.
_CAL_EN_ORG_A = ("Nor", "Bel", "Cal", "Dun", "Est", "Fal", "Gren", "Hal", "Ivo", "Kel", "Lor", "Mar", "Ost", "Pel",
                 "Quen", "Ros", "Tal", "Ver", "Wyn", "Ard", "Bram", "Cor", "Dal", "Elm")
_CAL_EN_ORG_B = ("vale", "brook", "ford", "mont", "wick", "stead", "holm", "gate", "ridge", "crest", "field", "haven")
_CAL_EN_ORG_C = ("Logistics", "Foods", "Health", "Systems", "Analytics", "Supplies", "Travel", "Insurance", "Energy",
                 "Retail", "Engineering", "Media", "Bank", "Clinics")
_CAL_EN_FIRST = ("Anna", "Ben", "Chloe", "Daniel", "Emma", "Farid", "Grace", "Hiro", "Isabel", "Jonas", "Kate", "Leo",
                 "Maya", "Nikhil", "Olivia", "Priya", "Ravi", "Sofia", "Tom", "Wei", "Yusuf", "Lena", "Marco", "Aisha")
_CAL_EN_LAST = ("Patel", "Nguyen", "Okafor", "Larsen", "Moreau", "Castillo", "Brennan", "Kowalski", "Haddad", "Tanaka",
                "Silva", "Fischer", "Osei", "Romero", "Lindqvist", "Grant")
_CAL_ZH_ORG_A = "华恒瑞嘉远泰鼎盛宏安信达通博锦川辰越启明"
_CAL_ZH_ORG_C = ("物流", "科技", "贸易", "医疗", "食品", "能源", "零售", "传媒", "建设", "保险")
_CAL_ZH_ORG_S = ("有限公司", "股份有限公司", "集团", "有限责任公司")
_CAL_ZH_PERSON = ("张伟", "李娜", "王磊", "刘洋", "陈静", "杨帆", "赵敏", "黄涛", "周婷", "吴昊", "孙悦", "马超", "朱丽",
                  "胡斌", "郭芳", "林峰")
_CAL_ZH_CITY = ("北京", "上海", "广州", "深圳", "成都", "杭州", "武汉", "西安", "南京", "苏州")
_CAL_EN_ITEM = ("office chairs", "laptops", "printer toner", "safety boots", "standing desks", "monitors",
                "coffee machines", "network switches", "uniforms", "delivery vans")
_CAL_ZH_ITEM = ("办公椅", "笔记本电脑", "打印机硒鼓", "劳保鞋", "升降桌", "显示器", "咖啡机", "交换机", "工作服", "货车")
_CAL_EN_DEVICE = ("tablet", "smart speaker", "router", "e-bike battery", "headset", "thermostat", "card reader")
_CAL_ZH_DEVICE = ("平板电脑", "智能音箱", "路由器", "电动车电池", "耳机", "温控器", "刷卡机")

CAL_EN = {
    "policy": [
        "This policy applies to all full-time and part-time employees of {org}, including staff on fixed-term "
        "contracts.",
        "Travel expenses are reimbursed only when the original receipts are submitted within {days} days of the trip.",
        "Public holidays that fall on a weekend are observed on the next working day.",
        "Employees who work on a public holiday receive double pay for the hours worked, payable in the following "
        "pay cycle.",
        "This version supersedes all earlier versions of the policy, including the interim guidance issued on {date}.",
        "Where this policy conflicts with a local collective agreement, the collective agreement takes precedence.",
        "Meal allowances are capped at {amount} per day and are not payable when meals are provided by the host.",
        "Requests for annual leave must be approved by the line manager at least {n} working days in advance.",
        "Unused leave of up to {n} days may be carried over to the next calendar year; any excess is forfeited.",
        "Refunds are issued to the original payment method within {days} business days of approval.",
        "Items marked as final sale cannot be returned or exchanged unless they arrive damaged.",
        "A late fee of {pct} of the outstanding balance is charged for every month the invoice remains unpaid.",
        "The warranty does not cover damage caused by misuse, unauthorised repairs or normal wear and tear.",
        "Contractors are not eligible for the wellness stipend unless their agreement explicitly says otherwise.",
        "Exceptions to this rule may be granted in writing by the Head of Finance on a case-by-case basis.",
        "Any overtime must be authorised in advance; unauthorised overtime will not be compensated.",
        "Mileage is reimbursed at {amount} per kilometre for journeys made in a private vehicle.",
        "Economy class is the default for all flights shorter than {n} hours.",
        "Staff on probation are entitled to sick leave but not to paid study leave.",
        "The notice period for resignation is {n} weeks for staff and {n2} weeks for managers.",
        "If the approver is absent, the request passes to their deputy after two working days.",
        "Claims submitted after the end of the financial year will be rejected without review.",
        "Gifts worth more than {amount} must be declared to the compliance team within five days.",
        "The discount applies only to orders placed through the online store and cannot be combined with other "
        "offers.",
        "Parental leave of {n} weeks is available to employees with at least twelve months of continuous service.",
        "Remote work is permitted up to {n} days per week, subject to the needs of the team.",
        "The company will cover the cost of one professional certification per year, up to {amount}.",
        "All changes to this policy take effect from {date} and apply to claims made on or after that date.",
        "Invoices must quote a valid purchase order number, otherwise payment will be delayed.",
        "Equipment lost through negligence may be charged to the employee at its depreciated value.",
        "Hotel stays are limited to {amount} per night in major cities and {amount2} elsewhere.",
        "Receipts in a foreign currency are converted at the rate on the day the expense was incurred.",
        "Members of the {team} team who are on call over a weekend receive one day of time off in lieu.",
        "The policy owner reviews this document at least once a year and publishes any changes on the intranet.",
        "Taxis are reimbursed only when public transport is unavailable or the journey starts before 6 a.m.",
        "Where a claim is rejected, the employee may appeal to the finance manager within {days} days.",
        "Alcohol is not reimbursable except at client events approved in advance by a director.",
        "Customers may cancel the subscription at any time; the cancellation takes effect at the end of the "
        "current billing period.",
        "Deposits are non-refundable if the booking is cancelled less than {n} days before the arrival date.",
        "Personal use of company vehicles is not allowed outside the hours stated in the vehicle agreement.",
        "Requests must be submitted through the HR portal no later than {n} business days before the start date.",
        "Approval is at the sole discretion of the department head and may be withdrawn at any time.",
        "The following conditions must be met before a claim can be approved.",
        "Employees must notify their manager as soon as reasonably practicable if they are unable to attend work.",
        "A medical certificate is required for any absence of more than three consecutive working days.",
        "Any request received after the deadline will be processed in the next payroll cycle.",
        "Employees who are unsure whether an expense is eligible should seek approval before incurring it.",
        "Annual leave accrues on a pro rata basis for part-time employees.",
        "The standard working week is {n} hours, excluding unpaid meal breaks.",
        "Where an employee leaves the company, any accrued but untaken leave will be paid out in the final salary.",
        "The company may request supporting documentation at any stage of the review.",
        "Late submissions will only be accepted in exceptional circumstances and with written approval.",
        "Customers who wish to return an item must contact us within {days} days of delivery.",
        "Returned items must be unused, in their original packaging and accompanied by proof of purchase.",
        "Shipping costs for returns are the responsibility of the customer unless the item is faulty.",
        "Refunds do not include the original delivery charge.",
        "Employees must use the corporate card for all business travel bookings where possible.",
        "Upgrades to business class are permitted only for flights longer than {n} hours and with prior approval.",
        "This policy will be reviewed annually and updated as necessary to reflect changes in legislation.",
        "Managers are responsible for ensuring that their team members are aware of this policy.",
        "Any breach of this policy should be reported to the compliance team immediately.",
        "The benefit is not transferable and cannot be exchanged for cash.",
        "Claims must be submitted using the standard expense form and include itemised receipts.",
        "Part-time employees are entitled to the same benefits on a pro rata basis.",
    ],
    "email": [
        "Thanks for getting back to me so quickly about the {item} order.",
        "I wanted to follow up on the invoice we discussed last week.",
        "As agreed on the call, we will move the delivery to {date}.",
        "Could you please confirm whether the revised quote still includes installation?",
        "Unfortunately the shipment arrived with two cartons missing, so we cannot sign off on it yet.",
        "I have attached the signed contract and the updated schedule for your records.",
        "Please let me know if anything in the proposal needs to change before Friday.",
        "Our finance team has approved the payment, and it should reach your account within {days} days.",
        "Just a quick reminder that the deadline for submitting the forms is {date}.",
        "I'm out of the office until {date}; for urgent matters please contact {person}.",
        "We noticed a discrepancy of {amount} between the invoice and the purchase order.",
        "Would it be possible to extend the trial by another two weeks?",
        "I spoke with {person} this morning and she is happy to proceed with the second option.",
        "The venue can hold up to {n} people, so we should be fine with the current list.",
        "Apologies for the delay in replying; things have been hectic with the quarter-end close.",
        "Can we schedule a short call on Tuesday to go through the remaining questions?",
        "The price increase will apply to all renewals after {date}.",
        "Please treat this as the final version; the earlier draft should be discarded.",
        "We would prefer to keep the original delivery address unless that causes problems on your side.",
        "Our records show the account was cancelled on {date}, but the charge was still taken.",
        "If you need anything else from us, just reply to this email.",
        "I have copied {person} from procurement so she can follow up on the paperwork.",
        "The meeting notes are below, together with the action items for each team.",
        "We have decided to go ahead with {org} for the next phase of the project.",
        "The {item} you ordered are back in stock and can ship on {date}.",
        "Could you send over the certificate of insurance before the contractors arrive on site?",
        "I have updated the budget to reflect the lower freight costs you mentioned.",
        "Our legal team needs a few more days to review the indemnity clause.",
        "Let me know if the new time works for everyone, otherwise I'll propose another slot.",
        "The refund of {amount} has been processed and should appear on your statement shortly.",
    ],
    "ticket": [
        "Customer reports that the {device} stops charging after a few minutes.",
        "Priority: {prio}. Opened by {person} on {date}.",
        "Steps to reproduce: log in, open the billing page and click Download Invoice.",
        "Expected result: the invoice PDF downloads. Actual result: a blank page is shown.",
        "The customer has already tried restarting the device and reinstalling the app.",
        "Issue started after the update to version {ver}.",
        "Affected users: about {n} accounts in the {region} region.",
        "Workaround: clearing the browser cache resolves the problem temporarily.",
        "Customer is asking for a refund of {amount} for the days the service was unavailable.",
        "Escalated to tier 2 because the error persists after a password reset.",
        "Agent note: waiting for the customer to send a screenshot of the error message.",
        "The order was marked as delivered, but the customer says the parcel never arrived.",
        "Please check whether the subscription was renewed twice this month.",
        "The customer's contract includes priority support with a four-hour response time.",
        "Resolution: replaced the faulty {device} and confirmed the connection is stable.",
        "Status changed from Open to Pending on {date}.",
        "Related tickets: #{code2}, #{code3}.",
        "The customer would like to change the delivery slot to the afternoon.",
        "Login fails with a message saying the session has expired, even right after signing in.",
        "Internal note: do not close until the billing team confirms the credit.",
        "The warranty expired {n} days ago, but the customer says the fault started earlier.",
        "SLA breach risk: first response due within {n} hours.",
        "The customer prefers to be contacted by email rather than by phone.",
        "The nightly sync job has failed every night since {date} with a timeout error.",
        "Reopened: the customer reports the same issue again after the fix.",
        "The customer was charged {amount} instead of the quoted price.",
        "Assigned to {person} in the {team} team for follow-up.",
        "The customer asks whether the replacement can be sent to a different address.",
        "Checked the logs: the payment gateway returned an error code for three attempts.",
        "Closing this ticket as a duplicate of the earlier report.",
    ],
    "table": [
        "The table below summarises the quarterly figures by region.",
        "Figures are in thousands of dollars and exclude tax.",
        "Totals may not add up exactly because of rounding.",
        "Source: internal finance report, {date}.",
        "Rows marked with an asterisk are provisional and may be revised.",
        "The second quarter includes a one-off payment of {amount} that will not recur.",
        "Headcount is measured on the last day of each quarter.",
        "The {region} figures were restated after an error in the March ledger was corrected.",
        "Prices listed are per unit and valid until {date}.",
        "Discounts shown in the last column apply only to orders above {n} units.",
        "Leave balances are shown in working days as of {date}.",
        "Delivery times are estimates and depend on stock at the regional warehouse.",
        "Blank cells mean that no data was reported for that period.",
        "The comparison with last year uses the same set of stores.",
        "All amounts are rounded to the nearest whole dollar.",
    ],
}
CAL_EN_TITLE = {"policy": ("{org} Travel and Expense Policy", "{org} Leave Policy", "{org} Refund and Returns Policy",
                           "{org} Staff Handbook, Section {n}", "Customer Terms of {org}"),
                "email": ("Subject: {item} order", "Subject: Follow-up on invoice", "Subject: Delivery date",
                          "Subject: Next steps with {org}"),
                "ticket": ("Ticket #{code}", "Support case {code}", "Incident #{code}"),
                "table": ("{org} quarterly summary", "Price list, {org}", "Leave balances by team")}
CAL_EN_HEADERS = (("Region", "Q1", "Q2", "Q3", "Q4"), ("Item", "Quantity", "Unit price", "Total"),
                  ("Employee", "Team", "Leave taken", "Leave remaining"), ("Store", "Sales", "Returns", "Net"),
                  ("Product", "List price", "Discount", "Net price"))

CAL_ZH = {
    "policy": [
        "本制度适用于{org}全体正式员工及劳务派遣人员。",
        "差旅费用须在出差结束后{days}日内凭原始发票报销，逾期不予受理。",
        "法定节假日安排加班的，按照不低于本人工资百分之三百的标准支付加班工资。",
        "本办法自{date}起施行，原有相关规定同时废止。",
        "员工年休假原则上应在当年度内休完，确需跨年度安排的，结转天数不得超过{n}天。",
        "住宿标准按城市等级执行，一线城市每晚不超过{amount}元。",
        "未经审批擅自加班的，不计发加班费。",
        "报销单据须经部门负责人签字确认后提交财务部审核。",
        "试用期员工不享受带薪培训假，但可以按规定申请病假。",
        "退款将在审核通过后{days}个工作日内原路退回。",
        "特价商品一经售出，除质量问题外不予退换。",
        "逾期付款的，每逾期一日按未付金额的千分之五支付违约金。",
        "因使用不当或私自拆修造成的损坏不在保修范围内。",
        "本制度与地方性法规不一致的，以地方性法规为准。",
        "特殊情况需要例外处理的，须经财务总监书面批准。",
        "员工离职应提前{n}日以书面形式通知公司。",
        "餐费补贴每人每天{amount}元，接待方提供餐食的当日不予发放。",
        "自驾车出差的，按每公里{amount}元的标准给予交通补贴。",
        "连续工作满一年的员工可享受{n}周的育儿假。",
        "价值超过{amount}元的礼品应在五个工作日内向合规部门申报。",
        "本制度由人力资源部负责解释。",
        "发票须注明有效的采购订单号，否则付款时间将相应顺延。",
        "因个人过失遗失公司设备的，按折旧后的价值赔偿。",
        "每位员工每年可报销一项职业资格考试费用，上限为{amount}元。",
        "远程办公每周不超过{n}天，并须提前报部门备案。",
        "外币票据按费用发生当日的汇率折算为人民币。",
        "审批人不在岗的，申请在两个工作日后自动转交其代理人。",
        "财务年度结束后提交的报销申请一律不予受理。",
        "{team}值班人员周末值班的，可在下周调休一天。",
        "客户可随时取消订阅，取消自当前计费周期结束时生效。",
        "入住前{n}天内取消预订的，定金不予退还。",
        "员工对报销审核结果有异议的，可在{days}日内向财务经理申请复核。",
        "公务用车不得用于私人用途，违反规定的按公司制度处理。",
        "年度体检费用由公司承担，家属体检费用自理。",
        "出租车费用仅在无公共交通或出行时间早于早上六点时予以报销。",
        "申请须通过人事系统提交，最迟不得晚于开始日期前{n}个工作日。",
        "是否批准由部门负责人酌情决定。",
        "报销申请须满足以下条件方可审批通过。",
        "员工因故不能出勤的，应当尽快通知直接上级。",
        "连续病假超过三个工作日的，须提供医疗机构出具的证明。",
        "截止日期后收到的申请将顺延至下一个工资发放周期处理。",
        "员工不确定某项费用能否报销的，应在发生费用前先行报批。",
        "非全日制员工的年假按实际工作时间折算。",
        "标准工作时间为每周{n}小时，不含用餐时间。",
        "员工离职时，已产生但未休的年假按规定折算工资一并结算。",
        "公司在审核过程中可随时要求提供相关证明材料。",
        "逾期提交的申请仅在特殊情况下经书面批准后受理。",
        "客户如需退货，应在签收后{days}日内联系客服。",
        "退回商品须未经使用、包装完好，并附购物凭证。",
        "非质量问题退货产生的运费由客户承担。",
        "退款金额不包含原订单的运费。",
        "差旅预订应尽量使用公司商务卡支付。",
        "飞行时间超过{n}小时的航班经事先批准可乘坐商务舱。",
        "本制度每年复审一次，并根据法律法规的变化适时修订。",
        "各部门负责人应确保本部门员工知悉本制度。",
        "发现违反本制度的行为应立即向合规部门报告。",
        "该福利不得转让，也不得折现。",
        "报销须使用统一的费用报销单，并附明细发票。",
    ],
    "email": [
        "感谢您及时回复关于{item}订单的问题。",
        "上周我们讨论的发票事宜，想再跟您确认一下。",
        "按照电话中的约定，交货时间调整为{date}。",
        "请确认修改后的报价是否仍包含安装费用。",
        "很遗憾，这批货到货时少了两箱，我们暂时无法签收。",
        "附件是已签署的合同和更新后的排期，请查收。",
        "如方案需要调整，请在周五前告知。",
        "财务部已批准付款，预计{days}天内到账。",
        "温馨提醒：表格提交的截止日期为{date}。",
        "本人{date}前休假，紧急事务请联系{person}。",
        "我们发现发票与采购订单之间相差{amount}元。",
        "请问试用期能否再延长两周？",
        "今天上午和{person}沟通过，对方同意按第二个方案推进。",
        "会场最多可容纳{n}人，目前的名单没有问题。",
        "抱歉回复晚了，季度末结账这几天比较忙。",
        "周二方便的话我们约个简短的电话，把剩下的问题过一遍。",
        "涨价将适用于{date}之后的所有续约。",
        "请以本版为准，之前的草稿作废。",
        "记录显示账户已于{date}注销，但仍被扣费。",
        "如还需要其他材料，直接回复本邮件即可。",
        "我已抄送采购部的{person}，由其跟进后续手续。",
        "会议纪要如下，各组的待办事项也列在后面。",
        "我们决定下一阶段继续与{org}合作。",
        "您订购的{item}已经到货，可在{date}发出。",
        "施工人员进场前，请先提供保险证明。",
        "我已根据您提到的较低运费更新了预算。",
        "法务部还需要几天时间审核赔偿条款。",
        "新的时间如果大家都方便就定下来，否则我再另约。",
        "{amount}元的退款已经处理，稍后会显示在您的账单上。",
        "如有任何疑问，欢迎随时与我联系。",
    ],
    "ticket": [
        "客户反映{device}充电几分钟后就停止。",
        "优先级：{prio}。由{person}于{date}创建。",
        "复现步骤：登录后进入账单页面，点击下载发票。",
        "预期结果：下载发票文件；实际结果：页面空白。",
        "客户已尝试重启设备并重新安装应用，问题依旧。",
        "问题从升级到{ver}版本后开始出现。",
        "影响范围：{region}地区约{n}个账户。",
        "临时解决办法：清除浏览器缓存后可暂时恢复。",
        "客户要求退还服务中断期间的费用{amount}元。",
        "重置密码后仍然报错，已升级至二线支持。",
        "坐席备注：等待客户提供报错截图。",
        "订单显示已签收，但客户表示从未收到包裹。",
        "请核实本月订阅是否被重复续费。",
        "客户合同包含优先支持，响应时间为四小时。",
        "处理结果：更换故障{device}，确认连接已恢复稳定。",
        "状态于{date}由处理中变更为待客户确认。",
        "关联工单：{code2}、{code3}。",
        "客户希望将配送时段改到下午。",
        "登录时提示会话已过期，即使刚刚登录也是如此。",
        "内部备注：账务组确认退款前请勿关闭工单。",
        "保修已过期{n}天，但客户称故障更早就已出现。",
        "预警：须在{n}小时内首次响应。",
        "客户希望通过邮件而不是电话联系。",
        "自{date}起，同步任务每晚都因超时失败。",
        "工单重开：修复后客户再次遇到同样的问题。",
        "客户实际被扣款{amount}元，与报价不符。",
        "已分派给{team}的{person}跟进。",
        "客户询问能否将换货寄到另一个地址。",
        "查看日志：支付网关连续三次返回错误码。",
        "与此前的报告重复，关闭本工单。",
    ],
    "table": [
        "下表汇总了各地区的季度数据。",
        "单位：万元，不含税。",
        "因四舍五入，合计可能与分项之和略有出入。",
        "数据来源：内部财务报表，{date}。",
        "带星号的数据为初步统计，可能会调整。",
        "第二季度包含一笔{amount}元的一次性收入，今后不会重复发生。",
        "人数按每季度最后一天统计。",
        "{region}的数据在更正三月账目错误后已重新列示。",
        "所列价格为单价，有效期至{date}。",
        "最后一列的折扣仅适用于{n}件以上的订单。",
        "假期余额以工作日计，统计截至{date}。",
        "交货时间为预估值，取决于区域仓库的库存。",
        "空白单元格表示该期间未报送数据。",
        "同比比较采用相同的门店口径。",
        "所有金额均四舍五入到元。",
    ],
}
CAL_ZH_TITLE = {"policy": ("{org}差旅费用管理办法", "{org}员工休假制度", "{org}退换货政策", "{org}员工手册（第{n}章）"),
                "email": ("主题：{item}订单", "主题：发票跟进", "主题：交货时间确认", "主题：与{org}的下一步合作"),
                "ticket": ("工单 {code}", "服务请求 {code}", "故障单 {code}"),
                "table": ("{org}季度汇总", "{org}价格表", "各部门假期余额")}
CAL_ZH_HEADERS = (("地区", "一季度", "二季度", "三季度", "四季度"), ("项目", "数量", "单价", "金额"),
                  ("员工", "部门", "已休天数", "剩余天数"), ("门店", "销售额", "退货额", "净额"),
                  ("产品", "标价", "折扣", "净价"))

# conventional boilerplate that teachers reuse in every genre (the realistic false-positive risk: generic phrases
# that also occur in protected documents)
CAL_BOILER = {
    "en": (
        "For the avoidance of doubt, this policy does not apply to independent contractors.",
        "Nothing in this policy shall be construed as creating a contract of employment.",
        "The company reserves the right to amend or withdraw this policy at any time without prior notice.",
        "Employees are expected to comply with all applicable laws and regulations.",
        "Failure to comply with this policy may result in disciplinary action, up to and including termination of "
        "employment.",
        "If you have any questions about this policy, please contact the Human Resources department.",
        "All expenses must be reasonable, necessary and directly related to the business of the company.",
        "Reimbursement will be made in accordance with the procedures set out in this policy.",
        "Unless otherwise stated, all amounts are inclusive of applicable taxes.",
        "Any amounts payable under this agreement shall be paid within thirty days of receipt of a valid invoice.",
        "Notwithstanding the foregoing, the manager may approve exceptions in exceptional circumstances.",
        "This policy supersedes all previous policies, procedures and practices relating to the same subject.",
        "Employees are entitled to the public holidays listed in the schedule at the end of this document.",
        "Holidays that fall during a period of annual leave will not be counted as leave days.",
        "This agreement shall be governed by and construed in accordance with the laws of the state in which the "
        "company is registered.",
        "Please do not hesitate to contact me if you have any questions or need further information.",
        "Thank you for your patience and understanding while we look into this matter.",
        "We apologise for any inconvenience this may have caused.",
        "Please find attached the documents you requested.",
        "I look forward to hearing from you.",
        "Please let us know if there is anything else we can help you with.",
        "We are sorry to hear that you have experienced problems with your order.",
        "Our team is currently investigating the issue and will update you as soon as possible.",
        "Thank you for contacting customer support.",
        "Please reply to this message with your order number so that we can locate your account.",
        "The information in this table is provided for reference only and may be subject to change.",
        "Where there is any inconsistency between this policy and the employment contract, the employment contract "
        "prevails.",
        "Receipts must be retained for at least seven years for audit purposes.",
        "Approval must be obtained before any expenses are incurred.",
        "In the event of a dispute, the decision of the finance manager shall be final.",
        "The employee shall be reimbursed for all reasonable expenses incurred in the performance of their duties.",
        "Leave must be taken at a time agreed with the employee's manager.",
    ),
    "zh": (
        "为规范公司费用管理，结合公司实际情况，特制定本办法。",
        "本制度未尽事宜，按照国家有关法律法规执行。",
        "公司有权根据实际情况对本制度进行修订，修订后的制度自发布之日起生效。",
        "员工应当遵守国家法律法规和公司各项规章制度。",
        "违反本制度的，公司将视情节轻重给予相应处理，直至解除劳动合同。",
        "如对本制度有任何疑问，请咨询人力资源部。",
        "各项费用支出应当真实、合理，并与公司业务直接相关。",
        "费用报销按照本办法规定的程序办理。",
        "除另有说明外，所有金额均为含税金额。",
        "本合同项下应付款项应在收到合法有效发票后三十日内支付。",
        "本办法自发布之日起施行。",
        "员工依法享有国家规定的法定节假日。",
        "如有任何问题，请随时与我联系。",
        "感谢您的耐心等待与理解。",
        "给您带来的不便，我们深表歉意。",
        "附件是您需要的资料，请查收。",
        "期待您的回复。",
        "如还有其他需要帮助的地方，请随时告诉我们。",
        "我们已经收到您的反馈，正在加紧处理，有进展会第一时间通知您。",
        "感谢您联系客户服务中心。",
        "请回复您的订单号，以便我们查询您的账户信息。",
        "表中数据仅供参考，如有变动以最终公布为准。",
        "本制度与劳动合同约定不一致的，以劳动合同为准。",
        "原始票据应妥善保管，以备审计检查。",
        "所有费用须事先报批，未经批准的费用不予报销。",
        "发生争议的，由双方协商解决；协商不成的，提交公司所在地人民法院诉讼解决。",
    ),
}
CAL_GENRES = ("policy", "email", "ticket", "table")


def _cal_slots(rng, lang: str) -> dict:
    en = lang == "en"
    if en:
        org = f"{rng.choice(_CAL_EN_ORG_A)}{rng.choice(_CAL_EN_ORG_B)} {rng.choice(_CAL_EN_ORG_C)}"
        person = f"{rng.choice(_CAL_EN_FIRST)} {rng.choice(_CAL_EN_LAST)}"
        cur = rng.choice(("$", "€", "£", "A$"))
        amount = f"{cur}{rng.choice((25, 40, 60, 85, 120, 150, 180, 250, 400, 1200))}"
        amount2 = f"{cur}{rng.choice((90, 110, 130, 160))}"
        date = f"{rng.randint(1, 28)} {rng.choice(('January', 'March', 'April', 'June', 'July', 'September', 'October', 'November'))} {rng.choice((2025, 2026, 2027))}"
        region = rng.choice(("northern", "southern", "coastal", "metro", "EMEA", "APAC", "west"))
        team = rng.choice(("support", "logistics", "billing", "infrastructure", "field service"))
        item = rng.choice(_CAL_EN_ITEM)
        device = rng.choice(_CAL_EN_DEVICE)
        prio = rng.choice(("High", "Medium", "Low", "Urgent"))
    else:
        a, b = rng.sample(_CAL_ZH_ORG_A, 2)
        org = f"{rng.choice(_CAL_ZH_CITY)}{a}{b}{rng.choice(_CAL_ZH_ORG_C)}{rng.choice(_CAL_ZH_ORG_S)}"
        person = rng.choice(_CAL_ZH_PERSON)
        amount = str(rng.choice((30, 50, 80, 100, 150, 200, 300, 500, 800, 2000)))
        amount2 = str(rng.choice((260, 320, 380, 450)))
        date = f"{rng.choice((2025, 2026, 2027))}年{rng.randint(1, 12)}月{rng.randint(1, 28)}日"
        region = rng.choice(("华北", "华东", "华南", "西南", "西北", "华中"))
        team = rng.choice(("客服组", "物流部", "账务组", "运维部", "售后部"))
        item = rng.choice(_CAL_ZH_ITEM)
        device = rng.choice(_CAL_ZH_DEVICE)
        prio = rng.choice(("高", "中", "低", "紧急"))
    code = f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}-{rng.randint(10000, 99999)}"
    return {"org": org, "person": person, "amount": amount, "amount2": amount2, "date": date, "region": region,
            "team": team, "item": item, "device": device, "prio": prio, "code": code,
            "code2": str(rng.randint(10000, 99999)), "code3": str(rng.randint(10000, 99999)),
            "n": str(rng.choice((2, 3, 4, 5, 6, 8, 10, 12, 14, 20, 30, 45, 60, 90, 120))),
            "n2": str(rng.choice((6, 8, 12))), "days": str(rng.choice((5, 7, 10, 14, 15, 21, 30, 45, 60, 90))),
            "pct": f"{rng.choice((1, 1.5, 2, 3, 5))}%", "ver": f"{rng.randint(2, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}"}


def _cal_table(rng, lang: str, sl: dict) -> list[str]:
    headers = rng.choice(CAL_EN_HEADERS if lang == "en" else CAL_ZH_HEADERS)
    rows = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    names = (_CAL_EN_FIRST if lang == "en" else _CAL_ZH_PERSON) if headers[0] in ("Employee", "员工") else \
        (_CAL_ZH_CITY if lang == "zh" else ("North", "South", "East", "West", "Central", "Online", "Harbour", "Airport"))
    if headers[0] in ("Item", "Product", "项目", "产品"):
        names = _CAL_EN_ITEM if lang == "en" else _CAL_ZH_ITEM
    for nm in rng.sample(list(names), min(len(names), rng.randint(4, 8))):
        cells = [str(rng.choice((rng.randint(1, 99), rng.randint(100, 9999), round(rng.uniform(1, 500), 1))))
                 for _ in headers[1:]]
        rows.append("| " + " | ".join([nm] + cells) + " |")
    return rows


def calibration_narratives(n_per_cell: int = 40, seed: int = 20260925,
                           langs: tuple[str, ...] = ("en", "zh")) -> list[dict]:
    """Deterministic synthetic teacher-style narratives: ``n_per_cell`` per (genre x lang), each
    ``{"id", "genre", "lang", "text"}``. Used only to measure false positives of the gates."""
    import random
    out = []
    for lang in langs:
        bank, titles = (CAL_EN, CAL_EN_TITLE) if lang == "en" else (CAL_ZH, CAL_ZH_TITLE)
        joiner = " " if lang == "en" else ""
        for genre in CAL_GENRES:
            for i in range(n_per_cell):
                rng = random.Random(f"{seed}:{lang}:{genre}:{i}")
                sl = _cal_slots(rng, lang)
                lines = [rng.choice(titles[genre]).format(**sl)]
                pool = bank[genre]
                if genre == "policy":
                    k = rng.randint(12, min(30, len(pool)))
                    sents = rng.sample(pool, k)
                    per = rng.randint(3, 5)
                    for j in range(0, k, per):
                        sec = f"{j // per + 1}. " if rng.random() < 0.6 else ""
                        lines.append(sec + joiner.join(s.format(**sl) for s in sents[j:j + per]))
                elif genre == "email":
                    first = sl["person"].split()[0] if lang == "en" else sl["person"]
                    lines.append(f"Hi {first}," if lang == "en" else f"{first}您好：")
                    sents = rng.sample(pool, rng.randint(5, 10))
                    for j in range(0, len(sents), 2):
                        lines.append(joiner.join(s.format(**sl) for s in sents[j:j + 2]))
                    other = _cal_slots(rng, lang)["person"]
                    lines.append(rng.choice(("Best regards,", "Kind regards,", "Thanks again,")) + f"\n{other}"
                                 if lang == "en" else rng.choice(("祝好！", "谢谢！", "此致\n敬礼")) + f"\n{other}")
                elif genre == "ticket":
                    sents = rng.sample(pool, rng.randint(6, 12))
                    lines += [s.format(**sl) for s in sents]
                else:
                    pre = rng.sample(pool, rng.randint(2, 4))
                    lines.append(joiner.join(s.format(**sl) for s in pre))
                    lines += _cal_table(rng, lang, sl)
                    post = rng.sample([s for s in pool if s not in pre], rng.randint(2, 4))
                    lines.append(joiner.join(s.format(**sl) for s in post))
                    # a short policy paragraph after the table (tables usually come with rules)
                    lines.append(joiner.join(s.format(**sl) for s in rng.sample(bank["policy"], rng.randint(2, 4))))
                for b in rng.sample(CAL_BOILER[lang], rng.randint(2, 6)):          # boilerplate, anywhere
                    lines.insert(rng.randint(1, len(lines)), b)
                out.append({"id": f"cal:{lang}:{genre}:{i}", "genre": genre, "lang": lang,
                            "text": "\n".join(lines)})
    return out


def _plant(narrative: str, snippet: str, rng) -> str:
    lines = narrative.split("\n")
    lines.insert(rng.randint(1, len(lines)), snippet)
    return "\n".join(lines)


def content_mask(g: Gates, toks: list[str], w: np.ndarray) -> np.ndarray:
    """Per token start: True when the 8-word window starting there is NOT a deliberately dropped window (generic
    reference text or shared template/corpus text of our own suites), i.e. it is item content."""
    starts, ends, hs = ngram_windows(toks, w)
    ok = np.zeros(len(toks), bool)
    if len(hs):
        ok[starts] = g._lookup(g.ng_dropped, hs) < 0
    return ok


def _snippet(toks: list[str], w: np.ndarray, units: int, rng, ok: np.ndarray | None = None
             ) -> tuple[str | None, bool]:
    """A verbatim run of ``units`` half-units (12 words = 24) as space-joined normalised tokens (tokenises back to
    the same tokens), and whether it is item content (every 8-word window inside it kept in the index). The start is
    drawn among content runs when there are any (``ok`` = ``content_mask``), else among all runs."""
    starts, ends = _windows(w, units)
    if not len(starts):
        return None, False
    content = np.ones(len(starts), bool)
    if ok is not None:
        s8, e8 = _windows(w, NGRAM_UNITS)                  # 8-word windows start at 0..m-1 (ends non-decreasing)
        cum_bad = np.concatenate([[0], np.cumsum(~ok[:len(s8)])])
        t_max = np.searchsorted(e8, ends, side="right") - 1  # last 8-window inside [start, end)
        has = t_max >= starts
        content = ~has | (cum_bad[np.maximum(t_max, 0) + 1] - cum_bad[np.minimum(starts, len(s8))] == 0)
    pick = np.flatnonzero(content) if content.any() else np.arange(len(starts))
    i = int(pick[rng.randrange(len(pick))])
    return " ".join(toks[int(starts[i]):int(ends[i])]), bool(content[i])


def plain_prose_specific_share(g: Gates, lang: str) -> float:
    """Share of the 8-word / 16-char windows of the slot-free calibration sentences + boilerplate (ordinary prose,
    no names or numbers) that count as SPECIFIC. Tracks how well the reference covers ordinary vocabulary."""
    bank = CAL_EN if lang == "en" else CAL_ZH
    sents = [x for v in bank.values() for x in v if "{" not in x] + list(CAL_BOILER[lang])
    toks, w = tokenize((" " if lang == "en" else "").join(sents))
    st, en, _ = ngram_windows(toks, w)
    if not len(st):
        return 0.0
    return round(sum(g.is_specific(toks[a:b]) for a, b in zip(st.tolist(), en.tolist())) / len(st), 4)


def calibrate(gates: Gates | None = None, *, n_per_cell: int = 40, plants_per_source: int = 60,
              plant_units: tuple[int, ...] = (16, 24, 32), protected: Iterable[ProtectedDoc] | None = None,
              seed: int = 20260925, recall: bool = True) -> dict:
    """Counts-only calibration of the gates.

    False positives: ``calibration_narratives(n_per_cell)`` (synthetic teacher-style en/zh policy/email/ticket/table
    prose) through ``check_text``; also the share of their 8-word windows that count as specific (min unit DF <=
    ``NGRAM_RARE_DF``) and the matched-span statistics.
    Recall: per protected source, ``plants_per_source`` docs (deterministic, hash-ordered); from each one a verbatim
    run of ``u`` half-units (u in ``plant_units``: 8/12/16 words, 16/24/32 CJK chars) of a non-template segment (a
    segment in > ``NGRAM_MAX_DF`` docs of our own suites is shared prompt text, left out of the index by design) is
    planted into a narrative of the matching language and checked. Protected text never leaves this function."""
    import heapq
    import random
    g = gates or load_gates()
    narr = calibration_narratives(n_per_cell, seed)
    fp: dict[str, Counter] = defaultdict(Counter)
    win_tot = win_spec = max_spans = 0
    for n in narr:
        cell = f"{n['lang']}/{n['genre']}"
        res = g.check_segments([n["text"]])
        c = fp[cell]
        c["n"] += 1
        c["dropped"] += res["drop"]
        for h in res["hits"]:
            if h["gate"] == "ngram8":
                c["ngram_matched"] += 1
                c["ngram_spans"] += h["count"]
                c["ngram_specific_spans"] += h["specific_spans"]
                max_spans = max(max_spans, h["count"])
            if h["fired"]:
                c[h["gate"]] += 1
        toks, w = tokenize(n["text"])
        st, en, _ = ngram_windows(toks, w)
        for a, b in zip(st.tolist(), en.tolist()):
            win_tot += 1
            win_spec += g.is_specific(toks[a:b])
    tot = Counter()
    for c in fp.values():
        tot.update(c)
    out: dict[str, Any] = {
        "false_positive": {"n": tot["n"], "dropped": tot["dropped"],
                           "rate": round(tot["dropped"] / tot["n"], 4) if tot["n"] else 0.0,
                           "ngram8_fired": tot["ngram8"], "narratives_with_matched_span": tot["ngram_matched"],
                           "matched_spans": tot["ngram_spans"], "matched_specific_spans": tot["ngram_specific_spans"],
                           "window_specific_frac": round(win_spec / win_tot, 4) if win_tot else 0.0,
                           "plain_prose_specific_share": {lg: plain_prose_specific_share(g, lg) for lg in ("en", "zh")},
                           "max_spans_per_narrative": max_spans,
                           "per_cell": {k: dict(sorted(v.items())) for k, v in sorted(fp.items())}}}
    out["gates_fingerprint"] = g.fingerprint
    if not recall:
        return out

    # ---- recall on planted verbatim copies
    by_lang = {"en": [n["text"] for n in narr if n["lang"] == "en"], "zh": [n["text"] for n in narr if n["lang"] == "zh"]}
    own_seg_df: Counter = Counter()
    heaps: dict[str, list] = defaultdict(list)
    for i, d in enumerate(default_protected_docs() if protected is None else protected):
        if d.source != JEV_SOURCE:
            for sg in set(d.segments):
                own_seg_df[hashlib.sha1(sg.encode()).digest()[:8]] += 1
        key = hashlib.sha1(f"{d.source}:{i}".encode()).hexdigest()
        hp = heaps[d.source]
        item = (tuple(-b for b in bytes.fromhex(key)), i, d.segments)
        if len(hp) < plants_per_source * 3:
            heapq.heappush(hp, item)
        elif item > hp[0]:
            heapq.heapreplace(hp, item)
    recall: dict[str, dict] = {}
    agg: dict[int, Counter] = defaultdict(Counter)
    for src in sorted(heaps):
        docs = sorted(heaps[src], key=lambda t: t[0], reverse=True)       # smallest hash first
        per: dict[int, Counter] = defaultdict(Counter)
        used = 0
        for _, i, segs in docs:
            if used >= plants_per_source:
                break
            rng = random.Random(f"{seed}:{src}:{i}")
            cands = []
            for sg in segs:
                if src != JEV_SOURCE and own_seg_df[hashlib.sha1(sg.encode()).digest()[:8]] > NGRAM_MAX_DF:
                    continue
                toks, w = tokenize(sg)
                if int(w.sum()) >= max(plant_units):
                    cands.append((toks, w, content_mask(g, toks, w)))
            if not cands:
                continue
            used += 1
            toks, w, ok = cands[rng.randrange(len(cands))]
            zh = sum(1 for t in toks if _CJK_RE.match(t)) * 2 > len(toks)
            pool = by_lang["zh" if zh else "en"]
            for u in plant_units:
                snip, content = _snippet(toks, w, u, rng, ok)
                if snip is None:
                    per[u]["no_content_run"] += 1
                    continue
                per[u]["content" if content else "shared_text"] += 1
                text = _plant(pool[rng.randrange(len(pool))], snip, rng)
                res = g.check_segments([text])
                c = per[u]
                c["n"] += 1
                c["caught"] += res["drop"]
                c["ngram8"] += "ngram8" in res["reasons"]
                if content:
                    c["content_n"] += 1
                    c["content_caught"] += res["drop"]
        recall[src] = {f"{u // 2}w": dict(sorted(c.items())) for u, c in sorted(per.items())}
        for u, c in per.items():
            agg[u].update(c)
    out["recall"] = {"per_source": recall,
                     "total": {f"{u // 2}w": {**dict(sorted(c.items())),
                                              "rate": round(c["caught"] / c["n"], 4) if c["n"] else 0.0,
                                              "content_rate": round(c["content_caught"] / c["content_n"], 4)
                                              if c["content_n"] else 0.0}
                               for u, c in sorted(agg.items())}}
    return out


# ---------------------------------------------------------------------------------------------- CLI
def _probe(n: int, gates: Gates, workers: int = 1, file_name: str = "dev.jsonl") -> dict:
    """Speed + overlap probe on pool text: master-v3 raw dev files (never the reference sample), per builder.

    Pool builders that share templates/corpora with our own eval suites (long_*, mac_*, typed_*) are expected to hit
    those suites; the unrelated builders estimate the false-positive rate."""
    builders = sorted(p.parent.name for p in REF_RAW.glob("*/dev.jsonl"))
    per = max(1, n // max(1, len(builders)))
    objs, owner = [], []
    for bname in builders:
        for segs in reference_texts(REF_RAW, rows_per_builder=per, chars_per_builder=10 ** 12,
                                    file_name=file_name, builders=[bname]):
            objs.append({"id": f"{bname}:{len(objs)}", "text": "\n".join(segs)})
            owner.append(bname)
    rep = check_batch(objs, gates, workers=workers)
    per_builder: dict[str, Counter] = defaultdict(Counter)
    for bname in owner:
        per_builder[bname]["n"] += 1
    for d in rep.pop("dropped_ids"):
        bname = d["id"].split(":")[0]
        per_builder[bname]["dropped"] += 1
        for r in d["reasons"]:
            per_builder[bname][r] += 1
    rep["per_builder"] = {k: dict(v) for k, v in sorted(per_builder.items())}
    rep["texts_per_second"] = round(rep["n"] / rep["seconds"], 1) if rep["seconds"] else None
    return rep


def engine_classes() -> dict[str, type]:
    """Family code -> engine class of every ``macjev.hardfam.f<N>_*`` module that imports (sorted by number)."""
    import importlib
    out: dict[str, type] = {}
    here = Path(__file__).parent
    mods = sorted(here.glob("f[0-9]*_*.py"), key=lambda p: int(re.match(r"f(\d+)_", p.name).group(1)))
    for path in mods:
        try:
            mod = importlib.import_module(f"{__package__}.{path.stem}")
        except Exception:  # noqa: BLE001
            continue
        fam = getattr(mod, "FAMILY", None)
        for name, obj in vars(mod).items():
            if (isinstance(obj, type) and obj.__module__ == mod.__name__ and name.endswith("Engine")
                    and getattr(obj, "family", None) == fam and callable(getattr(obj, "generate", None))):
                out[fam] = obj
                break
    return out


def probe_engines(n: int = 300, families: list[str] | None = None, langs: tuple[str, ...] = ("en", "zh"),
                  seed: int = 1, gates: Gates | None = None, texts: dict | None = None) -> dict:
    """Precision probe on generated hard-family items (blueprint facts/values/code_text + question text + option
    names; no narrative yet): per family x lang, counts only."""
    import random
    g = gates or load_gates()
    out: dict[str, dict] = {}
    for fam, cls in engine_classes().items():
        if families and fam not in families:
            continue
        eng = cls()
        for lang in langs:
            try:
                items = eng.generate(random.Random(seed), n, split="train", lang=lang)
            except (TypeError, ValueError):
                items = eng.generate(random.Random(seed), n, lang=lang)
            t0 = time.time()
            rep = check_batch(items, g)
            c = {"n": rep["n"], "dropped": rep["dropped"], **{k: v for k, v in rep["by_gate"].items() if v},
                 "seconds": round(time.time() - t0, 2)}
            out[f"{fam}/{lang}"] = c
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="macjev.hardfam.contam")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(GATES_DIR))
    b.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    c = sub.add_parser("check")
    c.add_argument("--in", dest="inp", required=True)
    c.add_argument("--out")
    c.add_argument("--gates", default=str(GATES_DIR))
    p = sub.add_parser("probe")
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--gates", default=str(GATES_DIR))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--file", default="dev.jsonl", help="raw file name per builder (dev.jsonl | train.jsonl)")
    c.add_argument("--workers", type=int, default=1)
    e = sub.add_parser("probe-engines")
    e.add_argument("--n", type=int, default=300)
    e.add_argument("--families", default="")
    e.add_argument("--gates", default=str(GATES_DIR))
    k = sub.add_parser("calibrate")
    k.add_argument("--gates", default=str(GATES_DIR))
    k.add_argument("--n-per-cell", type=int, default=40)
    k.add_argument("--plants", type=int, default=60, help="planted copies per protected source and length")
    k.add_argument("--out", help="write the counts-only report here (e.g. <gates>/calibration.json)")
    k.add_argument("--no-recall", action="store_true", help="false-positive side only (no protected files read)")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        m = build_gates(a.out, workers=a.workers, log=lambda s: print(s, file=sys.stderr, flush=True))
        print(json.dumps({k: m[k] for k in ("sources", "rows_per_source", "unique_docs", "reference_rows", "ngram8",
                                             "minhash", "entity", "scenario")}, indent=1))
        return 0
    g = load_gates(a.gates)
    if a.cmd == "check":
        with open(a.inp) as f:
            objs = [json.loads(line) for line in f if line.strip()]
        rep = check_batch(objs, g, workers=a.workers)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
        rep.pop("dropped_ids")
        print(json.dumps(rep, indent=1))
        return 0
    if a.cmd == "calibrate":
        rep = calibrate(g, n_per_cell=a.n_per_cell, plants_per_source=a.plants, recall=not a.no_recall)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
        print(json.dumps(rep, indent=1, sort_keys=True))
        return 0
    if a.cmd == "probe-engines":
        fams = [f for f in a.families.split(",") if f] or None
        print(json.dumps(probe_engines(a.n, fams, gates=g), indent=1))
        return 0
    print(json.dumps(_probe(a.n, g, a.workers, a.file), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
