"""Assemble raw builder outputs into the token-counted training pool (CONTRACTS.md section 7).

    PYTHONPATH=src python -m macjev.assemble [--raw data/master-v3/raw] [--out data/master-v3/pool]
                                            [--config configs/macjev/quotas.json] [--workers N]

Every raw line of ``raw/<builder>/{train,dev,cal,test}.jsonl`` present at run time is accounted
for exactly once in ``pool/ledger.jsonl`` (kept / dropped with a reason / sealed test). Steps:

1. parse + ``schema.validate_record`` + split/file agreement + licence gate (no NC outside test)
   + category -> component mapping + globally unique ids;
2. exclusion hashes (``exclusions/*.jsonl`` + configured extra globs) with PER-SUITE granularity
   (``quotas.json`` ``exclusions``): structured/templated suites (typed_test, synthetic, Mac) match the
   whole state only; natural-language suites also match string leaves (and ``question.ins``) of
   >= 32 normalised characters, or shorter leaves that make up most of the state. Per-suite drop counts
   are reported and assembly FAILS when a component or builder loses > 5% of its rows to exclusions
   without an allowlisted reason;
   Every exclusion-like file under data/master-v3 and data/eval-v3 must be read or explicitly ignored
   (``assembly.ignored_exclusion_files``) -- an unread sealed-suite file fails the assembly;
3. cross-split isolation by group_id, by content hash of the whole state, by a near-duplicate state
   hash (case, whitespace and punctuation removed) and by content hash of every long, rare string
   inside the state (split priority test > dev > cal > train: the lower-priority row is dropped);
   sealed test rows are read only for these keys, never pooled;
4. exact + near-duplicate dedup within each pooled split (first occurrence wins);
5. render pieces with ``macjev.render`` for every configured tokenizer, count verdict and letter
   tokens; rows that raise ``InputBudgetError`` under any tokenizer are dropped and counted
   (membership stays identical across tokenizers); nothing is ever truncated. Budgets per category
   (``render.max_len`` + ``render.max_len_overrides``, 2026-09-24): long_* and mac_* rows may use the
   context limit (``"context_limit"`` = ``macjev.render.CONTEXT_LIMIT`` = 25,600 tokens), every other
   category keeps 8192; the header budget stays <= 2048;
6. write ``pool/<tok_tag>/`` (see ``macjev.pool``), the epoch plan, the report and the ledger into a
   staging directory ``pool/.staging``, run gates G1 + G2 (``macjev.data_gates``) and promote it only
   when both pass (otherwise exit non-zero, keep the previous pool and leave ``.staging`` for inspection).
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import pool as poolmod
from .paths import POOL_V3, RAW_V3, ROOT, base_dir
from .render import SHORT_MAX_LEN
from .schema import RecordError, content_hash, normalise_text, option_names, validate_record

DEFAULT_CONFIG = ROOT / "configs" / "macjev" / "quotas.json"
ALL_SPLITS = ("train", "dev", "cal", "test")
ASSEMBLER_VERSION = "macjev-assemble-v3"
STAGING = ".staging"
RAW_ERROR_REASONS = ("json_error", "schema", "split_mismatch", "licence_nc", "unmapped_category", "duplicate_id")


def _log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------
# config helpers
def load_config(path: Path | str | None = None) -> dict:
    cfg = json.loads(Path(path or DEFAULT_CONFIG).read_text())
    for key in ("components", "ablations", "render", "tokenizers", "assembly", "exclusions"):
        if key not in cfg:
            raise ValueError(f"quota config lacks {key!r}")
    component_map(cfg)
    poolmod.quota_streams(cfg)                 # validates length_split parts (sums, order, context limit)
    render_budgets(cfg)
    return cfg


def component_map(cfg: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for comp, spec in cfg["components"].items():
        for cat in spec["categories"]:
            if cat in out:
                raise ValueError(f"category {cat} assigned to both {out[cat]} and {comp}")
            out[cat] = comp
    return out


def render_budgets(cfg: dict) -> dict:
    """{"default": int, "overrides": [(patterns, int)], "max": int}; budgets may be "context_limit"."""
    r = cfg["render"]
    default = poolmod.resolve_len(r["max_len"])
    over = [(list(rule["categories"]), poolmod.resolve_len(rule["max_len"])) for rule in r.get("max_len_overrides", [])]
    return {"default": default, "overrides": over, "max": max([default] + [b for _, b in over])}


def max_len_for(cfg: dict, category: str) -> int:
    """Per-category total token budget (2026-09-24: long_* and mac_* up to the 25,600 context limit, others
    keep render.max_len); first matching override (fnmatch patterns) wins."""
    b = render_budgets(cfg)
    for pats, n in b["overrides"]:
        if any(fnmatch.fnmatchcase(category, pat) for pat in pats):
            return n
    return b["default"]


def head_max_for(cfg: dict, category: str, n_options: int) -> int:
    r = cfg["render"]
    for rule in r.get("head_max_overrides", []):
        if category in rule["categories"] and n_options >= rule["min_options"]:
            return int(rule["head_max"])
    return int(r["head_max_default"])


def is_nc(license: str, cfg: dict) -> bool:
    lic = str(license).lower()
    return any(re.search(p, lic) for p in cfg["assembly"]["nc_regexes"])


# ---------------------------------------------------------------------------------------------
# hashing keys
_NEAR_STRIP = re.compile(r"[\W_]+", re.UNICODE)


def near_norm(text: str) -> str:
    return _NEAR_STRIP.sub("", normalise_text(text))


def iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from iter_strings(v)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def record_keys(state: Any, question: dict | None, min_chars: int) -> dict:
    """Hash keys of one record. ``strings``: hash -> normalised length of every string in the state
    (exclusion matching); ``ins``: hash of question.ins; ``long``: state strings with >= min_chars
    normalised characters (isolation); ``state_len``: normalised length of the serialised state."""
    strings: dict[str, int] = {}
    long = set()
    for s in iter_strings(state):
        norm = normalise_text(s)
        if not norm:
            continue
        h = _sha(norm)
        strings[h] = len(norm)
        if len(norm) >= min_chars:
            long.add(h)
    ins, ins_len = None, 0
    if question is not None and isinstance(question.get("ins"), str) and normalise_text(question["ins"]):
        ins, ins_len = _sha(normalise_text(question["ins"])), len(normalise_text(question["ins"]))
    st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    return {"state": content_hash(state), "near_state": near_state_key(state),
            "state_len": max(1, len(normalise_text(st))), "strings": strings, "ins": ins, "ins_len": ins_len,
            "long": long}


def near_state_key(state: Any) -> str:
    """Hash of the state with case, whitespace and every punctuation / symbol removed (key order fixed), so
    "Row NUMBER 1!" and "row number 1" collide. Used for cross-split isolation (a dev/cal/test state that is a
    near-copy of a training state leaks just like an exact copy)."""
    st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True)
    return _sha(near_norm(st))


def exclusion_policy(cfg: dict, file_key: str) -> dict:
    """Matching policy of one exclusion file (``file_key`` = path relative to the data dir, e.g.
    ``exclusions/typed_test.jsonl``): first rule whose glob matches, else the default rule.

    mode ``state``: only a whole-state hash match drops a row (structured / templated suites: typed-decisions
    test, synthetic and Mac suites; their string leaves are template values shared with legitimate training
    rows). mode ``text``: whole-state match, plus a string leaf of the training state (or ``question.ins``)
    that equals an excluded natural-language text field and has >= ``leaf_min_chars`` normalised characters,
    plus a shorter leaf (>= ``dominant_min_chars``) that makes up >= ``dominant_fraction`` of the training
    state's text (the state *is* that sealed text, e.g. a MASSIVE utterance in {"request": ...})."""
    ex = cfg["exclusions"]
    for rule in ex["suites"]:
        if any(fnmatch.fnmatch(file_key, g) for g in rule["files"]):
            return {**ex["default"], **rule}
    return dict(ex["default"])


def _field_allowed(policy: dict, field: str) -> bool:
    fields = policy.get("text_fields", ["*"])
    base = re.sub(r"\[[^\]]*\]", "", field)
    return any(fnmatch.fnmatch(base, f) or fnmatch.fnmatch(field, f) for f in fields)


def exclusion_decision(keys: dict, excl: dict, policies: dict, cfg: dict) -> tuple[dict, set]:
    """({suite_label: match kind} that drop the row, {suite_label} of leaf matches that were NOT enforced).
    ``excl``: hash -> {(file_key, field)}; ``policies``: file_key -> policy (see ``exclusion_policy``)."""
    ex = cfg["exclusions"]
    leaf_min, dom_min, dom = int(ex["leaf_min_chars"]), int(ex["dominant_min_chars"]), float(ex["dominant_fraction"])
    enforced: dict[str, str] = {}
    ignored: set[str] = set()
    for fk, field in excl.get(keys["state"], ()):
        enforced.setdefault(policies[fk]["label"], "state")
    total = max(1, sum(keys["strings"].values()))
    items = [(h, n, n / total, "leaf") for h, n in keys["strings"].items() if h != keys["state"]]
    if keys["ins"]:
        items.append((keys["ins"], keys["ins_len"], 0.0, "ins"))
    for h, n, frac, where in items:
        for fk, field in excl.get(h, ()):
            pol = policies[fk]
            label = pol["label"]
            if label in enforced:
                continue
            if pol["mode"] == "text" and _field_allowed(pol, field):
                if n >= leaf_min:
                    enforced[label] = f"{where}_long"
                    continue
                if where == "leaf" and n >= dom_min and frac >= dom:
                    enforced[label] = "leaf_dominant"
                    continue
            ignored.add(label)
    return enforced, ignored - set(enforced)


def exact_key(state: Any, question: dict) -> str:
    return _sha(json.dumps({"s": state, "q": question}, ensure_ascii=False, sort_keys=True))


def near_key(state: Any, question: dict) -> str:
    st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True)
    crit = json.dumps(question.get("crit"), ensure_ascii=False, sort_keys=False)
    return _sha("\x1f".join([near_norm(st), question["t"], near_norm(question["ins"]), near_norm(crit)]))


# ---------------------------------------------------------------------------------------------
# exclusions
def load_exclusions(data_dir: Path, cfg: dict) -> tuple[dict[str, set[tuple[str, str]]], dict[str, dict]]:
    """hash -> {(file_key, field)}, plus per-file info (sha256, line counts, policy)."""
    files = sorted(glob.glob(str(data_dir / "exclusions" / "*.jsonl")))
    for pattern in cfg["assembly"].get("extra_exclusion_globs", []):
        files += sorted(glob.glob(str(data_dir / pattern)))
    table: dict[str, set[tuple[str, str]]] = defaultdict(set)
    info: dict[str, dict] = {}
    for f in files:
        fk = os.path.relpath(f, data_dir)
        n = bad = 0
        suites = Counter()
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                    h = e["hash"]
                    if not (isinstance(h, str) and len(h) == 64):
                        raise ValueError
                except Exception:
                    bad += 1
                    continue
                table[h].add((fk, str(e.get("field", "?"))))
                suites[str(e.get("suite", Path(f).stem))] += 1
                n += 1
        pol = exclusion_policy(cfg, fk)
        info[fk] = {"sha256": poolmod.sha256_file(Path(f)), "hashes": n, "malformed": bad,
                    "suites": dict(suites.most_common(5)), "label": Path(f).stem if fk.startswith("exclusions/") else fk,
                    "mode": pol["mode"], "text_fields": pol.get("text_fields", ["*"]), "why": pol.get("why")}
    return table, info


def exclusion_file_audit(data_dir: Path, cfg: dict, consumed: Iterable[str]) -> dict:
    """Every ``*.jsonl`` whose path mentions "exclusion" under ``data_dir`` (data/master-v3, pool excluded)
    and under the sibling ``eval-v3`` dir must either be consumed by ``load_exclusions`` or be listed in
    ``assembly.ignored_exclusion_files`` with a reason. Catches producers that write their sealed-suite hashes
    somewhere assemble does not read (e.g. data/eval-v3/long_grid/exclusions.jsonl)."""
    consumed = set(consumed)
    ignore_rules = cfg["assembly"].get("ignored_exclusion_files", [])
    found = []
    for base in (data_dir, data_dir.parent / "eval-v3"):
        if not base.exists():
            continue
        for f in sorted(base.rglob("*.jsonl")):
            rel = os.path.relpath(f, data_dir)
            parts = Path(rel).parts
            if "pool" in parts[:1] or "exclusion" not in rel.lower():
                continue
            found.append(rel)
    ignored, unconsumed = {}, []
    for rel in found:
        if rel in consumed:
            continue
        why = next((r["why"] for r in ignore_rules if any(fnmatch.fnmatch(rel, g) for g in r["globs"])), None)
        if why:
            ignored[rel] = why
        else:
            unconsumed.append(rel)
    return {"found": len(found), "consumed": sorted(consumed), "ignored": ignored, "unconsumed": unconsumed}


def exclusion_policies(cfg: dict, info: dict) -> dict[str, dict]:
    return {fk: {**exclusion_policy(cfg, fk), "label": v["label"]} for fk, v in info.items()}


# ---------------------------------------------------------------------------------------------
# raw scan
# Eval-only data that must never reach a training pool (2026-09-25): external benchmark copies (JevBench public items,
# the Decision Index 0.2 test-item export under data/external/decision_index_v0.2/) and our sealed eval suites.
EVAL_ONLY_ROOTS = (ROOT / "data" / "external", ROOT / "data" / "eval-v3")


def refuse_eval_only(path: Path) -> None:
    """Raise if ``path`` (after resolving symlinks) lies inside an eval-only root."""
    real = Path(path).resolve()
    for root in EVAL_ONLY_ROOTS:
        if real == root.resolve() or real.is_relative_to(root.resolve()):
            raise ValueError(f"refusing eval-only data as a pool source: {path} -> {real} (inside {root})")


def raw_files(raw_dir: Path) -> tuple[list[tuple[str, str, Path]], list[str]]:
    """(builder, split, path) for every top-level split file, and every other *.jsonl (ignored)."""
    found, ignored = [], []
    if not raw_dir.exists():
        return found, ignored
    refuse_eval_only(raw_dir)
    for bdir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for split in ALL_SPLITS:
            f = bdir / f"{split}.jsonl"
            if f.exists():
                refuse_eval_only(f)
                found.append((bdir.name, split, f))
        top = {bdir / f"{s}.jsonl" for s in ALL_SPLITS}
        for f in sorted(bdir.rglob("*.jsonl")):
            if f not in top:
                ignored.append(os.path.relpath(f, raw_dir))
    return found, ignored


class Row:
    __slots__ = ("builder", "split", "line", "rec", "status", "reason", "detail", "keys", "group", "id",
                 "component", "head_max", "max_len", "result")

    def __init__(self, builder, split, line):
        self.builder, self.split, self.line = builder, split, line
        self.rec = None
        self.status, self.reason, self.detail = "pending", None, None
        self.keys = None
        self.group = self.id = self.component = None
        self.head_max = None
        self.max_len = None
        self.result = None

    def drop(self, reason: str, detail: str | None = None):
        self.status, self.reason, self.detail = "dropped", reason, detail

    @property
    def ref(self) -> str:
        return f"{self.builder}/{self.split}.jsonl:{self.line}"


def scan_raw(raw_dir: Path, cfg: dict, comp_of: dict[str, str]) -> tuple[list[Row], dict]:
    min_chars = int(cfg["assembly"]["isolation_min_chars"])
    files, ignored = raw_files(raw_dir)
    rows: list[Row] = []
    file_info = {}
    seen_ids: dict[str, str] = {}
    for builder, split, path in files:
        file_info[f"{builder}/{split}.jsonl"] = {"sha256": poolmod.sha256_file(path), "builder": builder,
                                                 "split": split, "lines": 0}
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                file_info[f"{builder}/{split}.jsonl"]["lines"] += 1
                row = Row(builder, split, i)
                rows.append(row)
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        raise ValueError("not an object")
                except Exception as exc:  # noqa: BLE001
                    row.drop("json_error", str(exc)[:200])
                    continue
                if split == "test":
                    # sealed: only leakage keys, never labels
                    row.status = "sealed_test"
                    row.group = str(rec.get("group_id"))
                    row.id = str(rec.get("id"))
                    row.keys = record_keys(rec.get("state"), None, min_chars)
                    if row.id in seen_ids:
                        row.drop("duplicate_id_test", seen_ids[row.id])
                    seen_ids.setdefault(row.id, row.ref)
                    continue
                try:
                    validate_record(rec)
                except (RecordError, KeyError, TypeError, ValueError, AttributeError) as exc:
                    row.drop("schema", str(exc)[:200])
                    continue
                row.id, row.group = str(rec["id"]), str(rec["group_id"])
                if rec["split"] != split:
                    row.drop("split_mismatch", f"record split {rec['split']} in {split}.jsonl")
                    continue
                if is_nc(rec["license"], cfg):
                    row.drop("licence_nc", rec["license"])
                    continue
                if rec["category"] not in comp_of:
                    row.drop("unmapped_category", rec["category"])
                    continue
                # 2026-09-24: optional per-category split limits and deterministic subsampling
                # (long_typed: train only, ~7% of rows; its dev file alone is ~45M tokens).
                allowed = cfg["assembly"].get("category_splits", {}).get(rec["category"])
                if allowed is not None and split not in allowed:
                    row.drop("split_not_pooled", f"{rec['category']} pools only {allowed}")
                    continue
                keep = cfg["assembly"].get("category_keep_fraction", {}).get(rec["category"], {}).get(split)
                if keep is not None:
                    h = int(hashlib.sha256(str(rec["id"]).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                    if h >= float(keep):
                        row.drop("subsampled", f"{rec['category']} keep_fraction {keep}")
                        continue
                if row.id in seen_ids:
                    row.drop("duplicate_id", seen_ids[row.id])
                    continue
                seen_ids[row.id] = row.ref
                row.rec = rec
                row.component = comp_of[rec["category"]]
                row.head_max = head_max_for(cfg, rec["category"], len(option_names(rec["question"])))
                row.max_len = max_len_for(cfg, rec["category"])
                row.keys = record_keys(rec["state"], rec["question"], min_chars)
    return rows, {"files": file_info, "ignored_nested_jsonl": ignored}


# ---------------------------------------------------------------------------------------------
def apply_exclusions(rows: list[Row], excl: dict, policies: dict, cfg: dict) -> dict:
    hits, kinds, ignored_rows = Counter(), Counter(), Counter()
    by_comp = defaultdict(Counter)
    for r in rows:
        if r.status != "pending":
            continue
        enforced, ignored = exclusion_decision(r.keys, excl, policies, cfg)
        for s in ignored:
            ignored_rows[s] += 1
        if enforced:
            r.drop("excluded", ",".join(f"{s}({k})" for s, k in sorted(enforced.items()))[:300])
            for s, k in enforced.items():
                hits[s] += 1
                kinds[f"{s}:{k}"] += 1
                by_comp[r.component][s] += 1
    return {"dropped_rows_by_suite": dict(sorted(hits.items())),
            "dropped_rows_by_suite_kind": dict(sorted(kinds.items())),
            "dropped_rows_by_component_suite": {c: dict(sorted(v.items())) for c, v in sorted(by_comp.items())},
            "leaf_matches_not_enforced_rows_by_suite": dict(sorted(ignored_rows.items())),
            "policies": {fk: {"label": p["label"], "mode": p["mode"]} for fk, p in sorted(policies.items())},
            "rule": {k: cfg["exclusions"][k] for k in ("leaf_min_chars", "dominant_min_chars", "dominant_fraction",
                                                       "max_drop_fraction")},
            "gate": exclusion_drop_gate(
                [(r.component, r.builder, r.split, r.reason) for r in rows
                 if r.split != "test" and r.reason not in RAW_ERROR_REASONS and r.component is not None], cfg)}


def exclusion_drop_gate(entries: Iterable[tuple[str, str, str, str | None]], cfg: dict) -> dict:
    """entries: (component, builder, split, drop reason or None) of every validated train/dev/cal row.
    FAIL when a component, a builder, or one split of a builder (>= ``min_rows_split`` rows, so that dev/cal
    cannot be gutted unnoticed behind a large train split) loses more than ``max_drop_fraction`` of its rows
    to exclusions, unless it has an allowlisted reason in ``exclusions.allowlist`` (keys: component or
    builder name; a builder entry also covers that builder's splits)."""
    ex = cfg["exclusions"]
    limit, allow = float(ex["max_drop_fraction"]), ex.get("allowlist", {})
    min_split = int(ex.get("min_rows_split", 50))
    tot, drop = Counter(), Counter()
    for comp, builder, split, reason in entries:
        for key in (f"component:{comp}", f"builder:{builder}", f"builder_split:{builder}/{split}"):
            tot[key] += 1
            drop[key] += reason == "excluded"
    table, failing, allowed = {}, [], {}
    for key in sorted(tot):
        frac = drop[key] / tot[key]
        kind, name = key.split(":", 1)
        table[key] = {"rows": tot[key], "excluded": drop[key], "fraction": round(frac, 5)}
        if frac <= limit or (kind == "builder_split" and tot[key] < min_split):
            continue
        reason = allow.get(name) or (allow.get(name.split("/")[0]) if kind == "builder_split" else None)
        if reason:
            allowed[key] = reason
        else:
            failing.append(key)
    return {"pass": not failing, "max_drop_fraction": limit, "min_rows_split": min_split, "failing": failing,
            "allowlisted": allowed, "by": table}


def apply_isolation(rows: list[Row], cfg: dict) -> dict:
    prio = {s: i for i, s in enumerate(cfg["assembly"]["split_priority"])}  # lower index = higher priority
    fanout_cap = int(cfg["assembly"]["isolation_max_group_fanout"])
    live = [r for r in rows if r.keys is not None and r.reason not in ("json_error", "duplicate_id")]
    by_group: dict[str, set[str]] = defaultdict(set)
    by_state: dict[str, set[str]] = defaultdict(set)
    by_near: dict[str, set[str]] = defaultdict(set)
    by_long: dict[str, set[str]] = defaultdict(set)
    long_groups: dict[str, set[str]] = defaultdict(set)
    for r in live:
        by_group[r.group].add(r.split)
        by_state[r.keys["state"]].add(r.split)
        by_near[r.keys["near_state"]].add(r.split)
        for h in r.keys["long"]:
            by_long[h].add(r.split)
            long_groups[h].add(r.group)
    template_cross = sum(1 for h, s in by_long.items() if len(s) > 1 and len(long_groups[h]) > fanout_cap)
    counts = Counter()
    for r in rows:
        if r.status != "pending":
            continue
        p = prio[r.split]
        for kind, splits in (("group", by_group[r.group]), ("state", by_state[r.keys["state"]]),
                             ("near_state", by_near[r.keys["near_state"]])):
            higher = sorted((s for s in splits if prio[s] < p), key=prio.get)
            if higher:
                r.drop(f"isolation_{kind}", higher[0])
                counts[f"{kind}:{r.split}<-{higher[0]}"] += 1
                break
        if r.status != "pending":
            continue
        for h in sorted(r.keys["long"]):
            if len(long_groups[h]) > fanout_cap:
                continue
            higher = sorted((s for s in by_long[h] if prio[s] < p), key=prio.get)
            if higher:
                r.drop("isolation_string", higher[0])
                counts[f"string:{r.split}<-{higher[0]}"] += 1
                break
    return {"dropped": dict(counts), "template_strings_shared_across_splits_allowed": template_cross,
            "fanout_cap": fanout_cap}


def apply_dedup(rows: list[Row], cfg: dict) -> dict:
    out = {}
    for split in cfg["assembly"]["dedup_splits"]:
        exact_seen: dict[str, Row] = {}
        near_seen: dict[str, Row] = {}
        c = Counter()
        for r in rows:
            if r.status != "pending" or r.split != split:
                continue
            ek, nk = exact_key(r.rec["state"], r.rec["question"]), near_key(r.rec["state"], r.rec["question"])
            first = exact_seen.get(ek)
            kind = "dup_exact"
            if first is None:
                first, kind = near_seen.get(nk), "dup_near"
            if first is not None:
                r.drop(kind, first.ref)
                c[kind] += 1
                if sorted(first.rec["label"]["valid"]) != sorted(r.rec["label"]["valid"]):
                    c[kind + "_label_conflict"] += 1
                continue
            exact_seen[ek] = r
            near_seen[nk] = r
        out[split] = dict(c)
    return out


# ---------------------------------------------------------------------------------------------
# rendering (worker side)
_W: dict = {}


def tokenizer_identity(repo: str) -> dict:
    path = base_dir(repo)
    files = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "tokenizer.model",
                 "special_tokens_map.json"):
        f = path / name
        if f.exists():
            files[name] = poolmod.sha256_file(f)
    return {"repo": repo, "path": os.path.relpath(path, ROOT), "revision": path.name, "files": files}


def load_tokenizer(repo: str):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    return AutoTokenizer.from_pretrained(base_dir(repo))


def _init_worker(tok_repos: dict, max_len: int):
    from .render import Renderer
    _W.clear()
    for tag, repo in tok_repos.items():
        tok = load_tokenizer(repo)
        _W[tag] = (Renderer(tok, "verdict", max_len=max_len), Renderer(tok, "letter", max_len=max_len))


def _render_chunk(items: list[tuple[int, Any, dict, int, int]]) -> list[tuple[int, dict]]:
    from .render import InputBudgetError
    out = []
    for idx, state, question, head_max, max_len in items:
        res = {}
        for tag, (rv, rl) in _W.items():
            try:
                pieces = rv.pieces(state, question)
                nv = len(rv.assemble(pieces, None, head_max=head_max, max_len=max_len).ids)
            except InputBudgetError as exc:
                res[tag] = ("budget", str(exc))
                continue
            try:
                nl, lnote = len(rl.assemble(pieces, None, head_max=head_max, max_len=max_len).ids), None
            except InputBudgetError as exc:
                nl, lnote = None, str(exc)
            lens = [len(pieces["prefix"]), len(pieces["head"])] + [len(o) for o in pieces["opts"]]
            flat = np.fromiter((t for seg in (pieces["prefix"], pieces["head"], *pieces["opts"]) for t in seg),
                               dtype=np.int32, count=sum(lens))
            res[tag] = ("ok", flat, lens, nv, nl, lnote, pieces["template"])
        out.append((idx, res))
    return out


def render_rows(rows: list[Row], cfg: dict, workers: int, chunk: int = 256) -> None:
    todo = [(i, r.rec["state"], r.rec["question"], r.head_max, r.max_len) for i, r in enumerate(rows)
            if r.status == "pending"]
    chunks = [todo[k:k + chunk] for k in range(0, len(todo), chunk)]
    # renderers at the largest budget; each row is checked against its own category budget (max_len_for)
    tok_repos, max_len = cfg["tokenizers"], render_budgets(cfg)["max"]
    if workers <= 0:
        _init_worker(tok_repos, max_len)
        results = (res for c in chunks for res in _render_chunk(c))
        _consume(rows, results)
        return
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(tok_repos, max_len)) as ex:
        _consume(rows, (res for batch in ex.map(_render_chunk, chunks) for res in batch))


def _consume(rows: list[Row], results) -> None:
    for idx, res in results:
        r = rows[idx]
        bad = {t: v[1] for t, v in res.items() if v[0] == "budget"}
        if bad:
            r.drop("budget", json.dumps(bad, ensure_ascii=False)[:400])
        else:
            r.result = res


# ---------------------------------------------------------------------------------------------
def pool_row(r: Row, tag: str) -> tuple[dict, np.ndarray]:
    rec = r.rec
    names = option_names(rec["question"])
    soft = rec["label"].get("soft")
    _, flat, lens, nv, nl, _, template = r.result[tag]
    meta = {"id": rec["id"], "group_id": rec["group_id"], "source": rec["source"], "category": rec["category"],
            "component": r.component, "lang": rec["lang"], "qtype": rec["question"]["t"], "names": names,
            "valid_idx": [names.index(v) for v in rec["label"]["valid"]],
            "soft": None if soft is None else [float(soft[n]) for n in names],
            "n_tokens": {"verdict": nv, "letter": nl}, "license": rec["license"], "split": r.split,
            "head_max": r.head_max, "max_len": r.max_len, "builder": r.builder, "raw_ref": r.ref, "template": template, "_lens": lens}
    return meta, flat


def epoch_plan(cfg: dict, kept: list[Row], tags: list[str]) -> dict:
    """Per quota stream (``macjev.pool.quota_streams``: one per component, or one per length part of a
    component with ``length_split``, e.g. long -> long_le8k / long_gt8k): available train tokens vs target."""
    variants = {"full": set()} | {name: set(a["drop_sources"]) for name, a in cfg["ablations"].items()}
    streams = poolmod.quota_streams(cfg)
    plan = {"basis": "verdict readout input tokens of train rows, canonical order", "tokenizers": {},
            "streams": {k: {kk: v[kk] for kk in ("component", "min_tokens", "max_tokens")} for k, v in streams.items()},
            "warnings": []}
    for tag in tags:
        plan["tokenizers"][tag] = {}
        for vname, drop in variants.items():
            comps = {}
            train = [r for r in kept if r.split == "train" and r.rec["source"] not in drop]
            for comp, spec in streams.items():
                rs = [r for r in train if poolmod.stream_of(streams, r.component, r.result[tag][3]) == comp]
                avail = sum(r.result[tag][3] for r in rs)
                target = int(spec["tokens_per_epoch"])
                cap = float(spec["max_repeat"])
                implied = (target / avail) if avail else math.inf
                if not avail:
                    status = "empty"
                elif implied > cap:
                    status = "short"
                else:
                    status = "ok"
                effective = min(target, avail * cap)
                comps[comp] = {"component": spec["component"], "rows": len(rs), "tokens_available": avail,
                               "tokens_target": target,
                               "implied_repeat": None if math.isinf(implied) else round(implied, 4),
                               "max_repeat": cap, "effective_tokens": int(effective),
                               "shortfall_tokens": int(target - effective), "status": status,
                               "by_category": {c: sum(r.result[tag][3] for r in rs if r.rec["category"] == c)
                                               for c in spec["categories"]},
                               "by_source": dict(sorted(Counter(r.rec["source"] for r in rs).items()))}
                if spec["max_tokens"] is not None:
                    comps[comp]["length_range"] = [spec["min_tokens"], spec["max_tokens"]]
                if status != "ok":
                    plan["warnings"].append(
                        f"[{tag}/{vname}] component {comp} is {status}: {avail} tokens available, target {target}, "
                        f"implied repeat {comps[comp]['implied_repeat']} > max_repeat {cap}" if status == "short"
                        else f"[{tag}/{vname}] component {comp} has no train rows (target {target})")
            total_target = sum(c["tokens_target"] for c in comps.values())
            total_eff = sum(c["effective_tokens"] for c in comps.values())
            plan["tokenizers"][tag][vname] = {"components": comps, "tokens_target_total": total_target,
                                              "effective_tokens_total": total_eff}
    return plan


def _tok_stats(rows: list[Row], tag: str) -> dict:
    out = {}
    for split in poolmod.POOLED_SPLITS:
        rs = [r for r in rows if r.split == split]
        by = defaultdict(lambda: {"rows": 0, "verdict_tokens": 0, "letter_tokens": 0, "letter_unsupported": 0})
        for r in rs:
            _, _, _, nv, nl, _, _ = r.result[tag]
            # length:gt8k = rows above the round-2 8192 budget (their training/eval cost per token is higher;
            # cloud_v3/pod_pipeline.py prices dev passes with it)
            for key in ("component:" + r.component, "category:" + r.rec["category"], "source:" + r.rec["source"],
                        "lang:" + r.rec["lang"], "length:" + ("gt8k" if nv > SHORT_MAX_LEN else "le8k"), "total"):
                d = by[key]
                d["rows"] += 1
                d["verdict_tokens"] += nv
                d["letter_tokens"] += nl or 0
                d["letter_unsupported"] += nl is None
        lens = sorted(r.result[tag][3] for r in rs)
        pct = (lambda q: lens[min(len(lens) - 1, int(q * len(lens)))] if lens else 0)
        out[split] = {"by": dict(sorted(by.items())),
                      "verdict_len": {"p50": pct(.5), "p90": pct(.9), "p99": pct(.99), "max": lens[-1] if lens else 0}}
    return out


# ---------------------------------------------------------------------------------------------
def assemble(raw_dir: Path = RAW_V3, out_dir: Path = POOL_V3, config: Path | str | None = None,
             workers: int = 6, run_gates: bool = True, allow_raw_errors: bool = False, log=_log) -> dict:
    t0 = time.time()
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    cfg_path = Path(config or DEFAULT_CONFIG)
    cfg = load_config(cfg_path)
    comp_of = component_map(cfg)
    data_dir = raw_dir.parent
    rows, scan = scan_raw(raw_dir, cfg, comp_of)
    log(f"[assemble] scanned {len(rows)} raw lines from {len(scan['files'])} files ({time.time() - t0:.0f}s)")
    excl, excl_info = load_exclusions(data_dir, cfg)
    excl_audit = exclusion_file_audit(data_dir, cfg, excl_info)
    for rel in excl_audit["unconsumed"]:
        log(f"[assemble] FAIL exclusion file {rel} is neither read nor listed in assembly.ignored_exclusion_files")
    excl_hits = apply_exclusions(rows, excl, exclusion_policies(cfg, excl_info), cfg)
    for key in excl_hits["gate"]["failing"]:
        v = excl_hits["gate"]["by"][key]
        log(f"[assemble] FAIL exclusions drop {v['excluded']}/{v['rows']} ({v['fraction']:.1%}) of {key} "
            f"(> {excl_hits['gate']['max_drop_fraction']:.0%}, no allowlisted reason); suites: "
            f"{excl_hits['dropped_rows_by_component_suite'].get(key.split(':', 1)[1], {})}")
    iso = apply_isolation(rows, cfg)
    dedup = apply_dedup(rows, cfg)
    log(f"[assemble] gates on text done; rendering {sum(r.status == 'pending' for r in rows)} rows "
        f"({time.time() - t0:.0f}s)")
    render_rows(rows, cfg, workers)
    log(f"[assemble] rendered ({time.time() - t0:.0f}s)")
    kept = [r for r in rows if r.status == "pending"]
    for r in kept:
        r.status = "kept"
    tags = list(cfg["tokenizers"])

    staging = out_dir / STAGING  # inside the owned pool dir; promoted item by item on success
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    est = sum(sum(r.result[t][2]) for r in kept for t in tags) * 4 * 2 + 50_000_000
    if est > 100_000_000:
        from mac_laya.artifacts import resource_guard
        resource_guard(est)

    comp_ablations = {k: {"drop_sources": list(v["drop_sources"])} for k, v in cfg["ablations"].items()}
    tok_manifests = {}
    for tag in tags:
        tok_dir = staging / tag
        files = {}
        counts = {}
        for split in poolmod.POOLED_SPLITS:
            rs = [r for r in kept if r.split == split]
            metas, flats = zip(*[pool_row(r, tag) for r in rs]) if rs else ((), ())
            files.update(poolmod.write_split(tok_dir, split, list(metas), list(flats)))
            counts[split] = len(rs)
        manifest = {"format": poolmod.FORMAT_VERSION, "assembler": ASSEMBLER_VERSION, "tok_tag": tag,
                    "tokenizer": tokenizer_identity(cfg["tokenizers"][tag]), "template": _template(kept, tag),
                    "render": cfg["render"], "config_sha256": poolmod.sha256_file(cfg_path),
                    "ablations": comp_ablations, "counts": counts, "files": files,
                    "stats": _tok_stats(kept, tag)}
        (tok_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True))
        tok_manifests[tag] = manifest

    plan = epoch_plan(cfg, kept, tags)
    for w in plan["warnings"]:
        log("[assemble] WARNING " + w)
    with open(staging / "ledger.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"ref": r.ref, "builder": r.builder, "split": r.split, "line": r.line, "id": r.id,
                                "component": r.component, "status": r.status, "reason": r.reason, "detail": r.detail},
                               ensure_ascii=False) + "\n")
    accounting = defaultdict(lambda: Counter())
    for r in rows:
        accounting[f"{r.builder}/{r.split}"][r.status if r.status != "dropped" else "dropped:" + r.reason] += 1
    raw_errors = Counter(r.reason for r in rows if r.status == "dropped" and r.reason in RAW_ERROR_REASONS)
    letter_unsupported = {t: sum(r.result[t][4] is None for r in kept) for t in tags}
    report = {
        "assembler": ASSEMBLER_VERSION, "created_unix": int(time.time()), "config": os.path.relpath(cfg_path, ROOT)
        if cfg_path.is_absolute() and str(cfg_path).startswith(str(ROOT)) else str(cfg_path),
        "config_sha256": poolmod.sha256_file(cfg_path), "raw_dir": str(raw_dir), "raw": scan,
        "exclusion_files": excl_info, "exclusion_hashes": len(excl), "exclusion_file_audit": excl_audit,
        "exclusions": excl_hits,
        "isolation": iso, "dedup": dedup, "accounting": {k: dict(v) for k, v in sorted(accounting.items())},
        "totals": dict(Counter(r.status if r.status != "dropped" else "dropped:" + r.reason for r in rows)),
        "raw_errors": dict(raw_errors), "allow_raw_errors": allow_raw_errors,
        "budget_drops_by_category": dict(Counter(r.rec["category"] for r in rows if r.reason == "budget")),
        "head_max_override_rows": dict(Counter(r.split for r in kept if r.head_max != cfg["render"]["head_max_default"])),
        "render_budgets": {"default": render_budgets(cfg)["default"], "max": render_budgets(cfg)["max"],
                           "rows_by_budget": {str(k): v for k, v in Counter(r.max_len for r in kept).items()}},
        "kept_over_8192_by_split_category": {s: dict(Counter(r.rec["category"] for r in kept if r.split == s and
                                                             r.result[tags[0]][3] > SHORT_MAX_LEN))
                                             for s in poolmod.POOLED_SPLITS},
        "letter_unsupported_rows": letter_unsupported,
        "kept_by_license": dict(sorted(Counter(r.rec["license"] for r in kept).items())),
        "kept_unclear_license_rows": sum(str(r.rec["license"]).lower().startswith("unclear") for r in kept),
        "kept_by_split_component": {s: dict(Counter(r.component for r in kept if r.split == s))
                                    for s in poolmod.POOLED_SPLITS},
        "sources": _source_inventory(raw_dir, scan),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (staging / "assembly_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (staging / "epoch_plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False))

    ok = excl_hits["gate"]["pass"] and not excl_audit["unconsumed"]
    if raw_errors and not allow_raw_errors and cfg["assembly"].get("strict_raw", True):
        log(f"[assemble] FAIL raw errors present: {dict(raw_errors)} (fix the builders or pass --allow-raw-errors)")
        ok = False
    gates = {}
    if run_gates:
        from .data_gates import run_gates as _run_gates
        gates = _run_gates(staging, raw_dir, cfg_path, log=log, allow_raw_errors=allow_raw_errors)
        ok = ok and all(g["pass"] for g in gates.values())
    write_bundle_manifest(staging, out_dir, cfg_path)
    result = {"ok": ok, "staging": str(staging), "out": str(out_dir), "report": report, "plan": plan,
              "gates": {k: v["pass"] for k, v in gates.items()}}
    if ok:
        promote(staging, out_dir)
        write_bundle_manifest(out_dir, out_dir, cfg_path)
        log(f"[assemble] promoted pool to {out_dir}")
    else:
        log(f"[assemble] NOT promoted; inspect {staging}")
    return result


PREVIOUS = ".previous"


def promote(staging: Path, out_dir: Path) -> None:
    """Replace the pool in ``out_dir`` by the staged one. The old pool is first moved aside into
    ``.previous`` (renames only, same file system) and deleted only after every staged item is in place,
    so an interrupted promotion never leaves a half-deleted pool without a copy of the old one."""
    prev = out_dir / PREVIOUS
    if prev.exists():
        shutil.rmtree(prev)
    prev.mkdir()
    for p in out_dir.iterdir():
        if p.name not in (STAGING, PREVIOUS):
            p.rename(prev / p.name)
    for p in sorted(staging.iterdir()):
        p.rename(out_dir / p.name)
    staging.rmdir()
    shutil.rmtree(prev)


def _template(kept: list[Row], tag: str) -> str:
    ts = sorted({r.result[tag][6] for r in kept})
    from .render import TEMPLATE_VERSION
    return ts[0] if len(ts) == 1 else (",".join(ts) if ts else TEMPLATE_VERSION)


def _source_inventory(raw_dir: Path, scan: dict) -> dict:
    """Builder manifests' source/licence/revision entries, copied verbatim for the model card."""
    out = {}
    for builder in sorted({v["builder"] for v in scan["files"].values()}):
        m = raw_dir / builder / "manifest.json"
        if m.exists():
            try:
                data = json.loads(m.read_text())
                out[builder] = {"manifest_sha256": poolmod.sha256_file(m), "sources": data.get("sources"),
                                "builder_version": data.get("builder_version", data.get("version"))}
            except Exception as exc:  # noqa: BLE001
                out[builder] = {"error": f"unreadable manifest: {exc}"}
        else:
            out[builder] = {"error": "no manifest.json"}
    return out


def write_bundle_manifest(pool_dir: Path, final_dir: Path, cfg_path: Path) -> dict:
    """Exactly what the cloud needs: pool files (as they will live at final_dir), config, reader code."""
    entries = []

    def add(path: Path, rel: str, role: str):
        entries.append({"path": rel, "role": role, "bytes": path.stat().st_size, "sha256": poolmod.sha256_file(path)})

    def rel_final(p: Path) -> str:
        q = final_dir / p.relative_to(pool_dir)
        try:
            return os.path.relpath(q, ROOT)
        except ValueError:
            return str(q)

    for p in sorted(pool_dir.rglob("*")):
        if p.is_file() and p.name != "bundle_manifest.json" and not ({STAGING, PREVIOUS} & set(p.relative_to(pool_dir).parts)):
            role = "pool-data" if p.parent.name in poolmod.TOK_TAGS else ("gate-report" if p.parent.name == "gates"
                                                                           else "pool-meta")
            add(p, rel_final(p), role)
    add(cfg_path, os.path.relpath(cfg_path, ROOT) if str(cfg_path).startswith(str(ROOT)) else str(cfg_path), "config")
    for mod in ("__init__.py", "pool.py", "paths.py", "schema.py", "render.py", "readout.py"):
        p = ROOT / "src" / "macjev" / mod
        if p.exists():
            add(p, os.path.relpath(p, ROOT), "code")
    bundle = {"format": "macjev-bundle-v1", "notes": "Upload every listed path (relative to the project root) and "
              "verify sha256. Raw builder data and exclusions are NOT needed on the cloud; ledger.jsonl is kept "
              "for audit. Reader: macjev.pool.load(tok_tag, split).",
              "total_bytes": sum(e["bytes"] for e in entries), "files": entries}
    (pool_dir / "bundle_manifest.json").write_text(json.dumps(bundle, indent=1))
    return bundle


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=str(RAW_V3))
    ap.add_argument("--out", default=str(POOL_V3))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--allow-raw-errors", action="store_true")
    a = ap.parse_args(argv)
    res = assemble(Path(a.raw), Path(a.out), a.config, a.workers, not a.no_gates, a.allow_raw_errors)
    print(json.dumps({"ok": res["ok"], "gates": res["gates"], "totals": res["report"]["totals"],
                      "warnings": res["plan"]["warnings"]}, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
