"""Shared machinery for adding a new source to the J5 text pool (data/pool-j5/ingest/<name>/train.jsonl).

An adapter yields logical records (``macjev.schema.make_record`` shape: state, question{t, ins, crit}, label{valid,
soft}, license, source, category, lang, group_id, meta). ``run_ingest`` then applies, in this order:

  1. schema validation and the licence whitelist (same rules as v4: no NC / ND / unclear in training)
  2. Decision Index public-suite exclusion hashes (data/master-v3/exclusions/*.jsonl): a row is dropped when its whole
     state, a long state string, its instructions or a long criterion equals a suite text. An instruction / criterion
     hash that occurs in >= 20 rows of the same source is a shared template string and does not drop a row (the v4
     rule); state and state-leaf matches always drop.
  3. the v4 contamination gates (data/synth-v4/_gates: n-gram / shingle / entity / scenario)
  4. isolation from the existing dev / cal splits (a training state that near-equals a dev / cal state is dropped)
  5. duplicates of rows already in the pool (text-v1 + earlier ingests) and inside the new source

and writes text rows in the text-v1 format with RWKV token counts. Every drop is counted by reason in manifest.json.
"""
from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing as mp
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from macjev.render import render_options, serialize_state  # noqa: E402
from macjev.schema import TRAINABLE_LICENSE_PREFIXES, content_hash, normalise_text, option_names, validate_record  # noqa: E402
from macjev.v4data.rowspec import forbidden_source  # noqa: E402

POOL = ROOT / "data/pool-j5"
BASE = POOL / "text-v1"
INGEST = POOL / "ingest"
EXCL = ROOT / "data/master-v3/exclusions"
GATES = ROOT / "data/synth-v4/_gates"
KEYS_CACHE = POOL / "keys-text-v1.pkl"
NC = re.compile(r"(^|[^a-z])(nc|nd|non-?commercial|research[- ]only)([^a-z]|$)", re.I)
_NEAR = re.compile(r"[\W_]+", re.UNICODE)
MIN_STATE_CHARS = 100          # isolation / state-level keys only for states with real content (v4 rule)
MAX_RWKV_TOKENS = 30000        # G1l training length is 34,304; leave room for the layout wrapper
# Benchmark families of the Decision Index. Third-party mixes (decision-mix-large, the Lemon mix) cannot prove which
# upstream split a row came from, and for several of these benchmarks the upstream validation split IS the scored test
# split. Rows of these families are therefore never taken from a third-party mix; they only enter through our own
# official-train ingesters (src/macjev/v4data/classa_*_train.py).
DI_FAMILY = re.compile(
    r"(^|[^a-z])(acos|absa|anli|hle|sata|vast|sgd|rtfm|arc|esci)([^a-z]|$)|api.?bank|ai2_arc|arc_science|arc-|banking77|bbh|"
    r"big.?bench|bfcl|gorilla|bpomp|bright(?!er)|boxoban|clinc|cladder|crux|chess|codenames|commonsense_?qa|cos_e|"
    r"contract.?nli|spam|enron|finentity|gpqa|gsm|habermas|hanabi|hellaswag|hover|appliance|humicroedit|mmlu|miniwob|"
    r"musr|nli4ct|new.?yorker|openbookqa|pop909|phish|ragtruth|routerbench|schema.guided|dstc8|scienceworld|"
    r"support.?ticket|toolret|zero-shot-stance|when2call|winogrande|cfcolor|isarcasm|webinstruct|theoremqa|scibench",
    re.I)


def near(text: str) -> str:
    return _NEAR.sub("", normalise_text(text))


def h8(text: str) -> bytes:
    return hashlib.sha1(text.encode("utf-8")).digest()[:8]


def row_keys(state_text: str, qtype: str, ins: str, options: list[str]) -> tuple[bytes, bytes | None]:
    """(row key: same state + same question + same options, state key or None for trivially short states)."""
    ns = near(state_text)
    row = h8("\x1f".join([ns, qtype, near(ins), near("\x1f".join(options))]))
    return row, (h8(ns) if len(ns) >= MIN_STATE_CHARS else None)


def licence_ok(lic: str) -> bool:
    lic = (lic or "").lower()
    return lic.startswith(tuple(p for p in TRAINABLE_LICENSE_PREFIXES if p != "unclear")) and not NC.search(lic)


def di_family(*names) -> str | None:
    """The Decision Index benchmark family a dataset / task name belongs to, or None."""
    m = DI_FAMILY.search(" ".join(str(n) for n in names if n))
    return m.group(0).strip(" /_-:|,\"'[]") if m else None


_LIC_MAP = (("apache", "apache-2.0"), ("mit", "mit"), ("bsd", "bsd"), ("cc0", "cc0-1.0"), ("cc-by-sa-4", "cc-by-sa-4.0"),
            ("cc-by-sa-3", "cc-by-sa-3.0"), ("cc-by-sa", "cc-by-sa-4.0"), ("cc-by-4", "cc-by-4.0"),
            ("cc-by-3", "cc-by-3.0"), ("cc-by-2", "cc-by-2.0"), ("odc", "odc-by"), ("cdla-permissive", "cdla-permissive"),
            ("cdla-sharing", "cdla-sharing"), ("cdla", "cdla"))


def normalise_licence(text: str) -> str | None:
    """Map a free-text licence note ("CC BY 4.0 (DPI)", "apache-2.0, Apache License 2.0 (DPI)") to one whitelisted
    identifier. Every comma-separated part must be a whitelisted licence, otherwise None (= do not train on it)."""
    out = []
    for part in re.split(r"[,;]", text or ""):
        p = re.sub(r"\(.*?\)", "", part).strip().lower()
        p = re.sub(r"\blicen[sc]e\b", "", p).strip()
        p = re.sub(r"[\s_]+", "-", p).replace("creative-commons-", "cc-").replace("attribution", "by")
        p = p.replace("cc-0", "cc0").replace("share-alike", "sa").replace("sharealike", "sa")
        if not p:
            continue
        hit = next((canon for pre, canon in _LIC_MAP if p.startswith(pre)), None)
        if hit is None or NC.search(p):
            return None
        out.append(hit)
    if not out:
        return None
    # the most restrictive part names the row (share-alike before attribution before permissive)
    order = ("cc-by-sa", "cdla-sharing", "odc", "cc-by", "cdla", "bsd", "mit", "apache", "cc0")
    return min(out, key=lambda x: next(i for i, pre in enumerate(order) if x.startswith(pre)))


_SCRIPTS = (("ja", re.compile(r"[\u3040-\u30ff]")), ("ko", re.compile(r"[\uac00-\ud7af]")),
            ("zh", re.compile(r"[\u4e00-\u9fff]")), ("ru", re.compile(r"[\u0400-\u04ff]")),
            ("ar", re.compile(r"[\u0600-\u06ff]")), ("hi", re.compile(r"[\u0900-\u097f]")),
            ("th", re.compile(r"[\u0e00-\u0e7f]")))
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_ASCII_LETTER = re.compile(r"[A-Za-z]")


def guess_lang(text: str) -> str:
    """Script-level language tag (zh / ja / ko / ru / ar / hi / th / en, "xx" = other Latin-script language)."""
    t = text[:4000]
    letters = len(_LETTER.findall(t))
    if not letters:
        return "en"
    for code, rx in _SCRIPTS:
        if len(rx.findall(t)) >= 0.2 * letters:
            return code
    return "en" if len(_ASCII_LETTER.findall(t)) >= 0.97 * letters else "xx"


def soft_dict(names: list[str], probs: list[float]) -> tuple[dict | None, list[str] | None]:
    """(soft label or None when the distribution is one-hot, argmax names). Returns (None, None) for an unusable
    vector (wrong length, negative, zero mass, or exactly uniform = no information)."""
    try:
        p = [float(x) for x in probs]
    except (TypeError, ValueError):
        return None, None
    if len(p) != len(names) or not p or min(p) < 0 or sum(p) <= 0:
        return None, None
    tot = sum(p)
    p = [x / tot for x in p]
    top = max(p)
    if len(p) > 1 and top - min(p) < 1e-9:
        return None, None
    valid = [names[p.index(top)]]
    if top >= 0.999:
        return None, valid
    return dict(zip(names, p)), valid


# ------------------------------------------------------------------------------------------------ existing pool keys
def _keys_of_lines(lines: list[str]) -> list[tuple[bytes, bytes | None]]:
    out = []
    for line in lines:
        r = json.loads(line)
        out.append(row_keys(r["state"], r["qtype"], r["ins"], r["options"]))
    return out


def _line_batches(path: Path, size: int = 2000):
    batch = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            batch.append(line)
            if len(batch) >= size:
                yield batch
                batch = []
    if batch:
        yield batch


def pool_keys(workers: int = 8, rebuild: bool = False) -> dict:
    """{"rows": set of row keys in text-v1 train/dev/cal, "heldout_states": state keys of dev + cal}; cached."""
    if KEYS_CACHE.exists() and not rebuild:
        return pickle.loads(KEYS_CACHE.read_bytes())
    rows, heldout = set(), set()
    with mp.Pool(workers) as pool:
        for split in ("train", "dev", "cal"):
            for keys in pool.imap_unordered(_keys_of_lines, _line_batches(BASE / f"{split}.jsonl"), chunksize=1):
                for rk, sk in keys:
                    rows.add(rk)
                    if split != "train" and sk is not None:
                        heldout.add(sk)
    out = {"rows": rows, "heldout_states": heldout}
    KEYS_CACHE.write_bytes(pickle.dumps(out, protocol=4))
    return out


def earlier_ingest_keys(skip: str) -> set:
    rows = set()
    for p in sorted(INGEST.glob("*/keys.pkl")):
        if p.parent.name != skip and not p.parent.name.startswith("_"):      # "_name" = smoke test, never counted
            rows |= pickle.loads(p.read_bytes())
    return rows


# ------------------------------------------------------------------------------------------------------- worker side
_excl = _gate = _tok = None
_allow: tuple = ()


def _init(use_gates: bool, allow_forbidden: tuple = ()):
    global _excl, _gate, _tok, _allow
    _allow = tuple(allow_forbidden)
    from rwkv_tok import RwkvWorldTokenizer
    _tok = RwkvWorldTokenizer()
    _excl = set()
    for p in sorted(EXCL.glob("*.jsonl")):
        with p.open() as f:
            for line in f:
                _excl.add(json.loads(line)["hash"])
    _gate = None
    if use_gates:
        from macjev.hardfam.contam import load_gates
        _gate = load_gates(GATES)


def _leaves(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from _leaves(v)


def exclusion_hits(r: dict) -> list[tuple[str, str]]:
    """(hash, kind) for every suite text this record contains; kind in state / leaf / ins / crit."""
    out = []
    st = r["state"]
    st_text = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
    if len(normalise_text(st_text)) >= 32:
        out.append((content_hash(st_text), "state"))
    obj = st
    if isinstance(st, str) and st[:1] in "{[":
        try:
            obj = json.loads(st)
        except ValueError:
            obj = st
    out += [(content_hash(s), "leaf") for s in _leaves(obj) if len(normalise_text(s)) >= 32]
    q = r["question"]
    if normalise_text(q["ins"]):
        out.append((content_hash(q["ins"]), "ins"))
    crit = q.get("crit")
    for k, v in (crit.items() if isinstance(crit, dict) else enumerate(crit or [])):
        for s in (k, v):
            if isinstance(s, str) and len(normalise_text(s)) >= 32:
                out.append((content_hash(s), "crit"))
    return [(h, kind) for h, kind in out if h in _excl]


def to_text_row(r: dict, component: str) -> dict:
    q = r["question"]
    names = option_names(q)
    state, options = serialize_state(r["state"]), render_options(q)
    soft = r["label"].get("soft")
    meta = dict(r.get("meta") or {})
    row = {k: r[k] for k in ("id", "group_id", "split", "source", "category", "lang", "license")}
    row.update(
        component=meta.pop("component", component), qtype=q["t"], weight=float(meta.pop("weight", 1.0)), state=state,
        ins=q["ins"], options=options, names=names, valid_idx=[names.index(v) for v in r["label"]["valid"]],
        soft=None if soft is None else [float(soft[n]) for n in names],
        soft_source=meta.pop("soft_source", "native" if soft is not None else None), meta=meta,
        state_key=hashlib.sha1(state.encode("utf-8")).hexdigest()[:20],
        n_tok={"qwen": None, "rwkv": {"state": _tok.count(state), "ins": _tok.count(q["ins"]),
                                      "opts": [_tok.count(o) for o in options]}},
        old=None)
    return row


def _work(job):
    records, component = job
    kept, pending, drops = [], [], collections.Counter()
    for r in records:
        try:
            validate_record(r)
        except Exception as e:  # noqa: BLE001
            drops[f"invalid:{type(e).__name__}"] += 1
            continue
        if not licence_ok(r["license"]):
            drops["license"] += 1
            continue
        if forbidden_source(r["source"]) and forbidden_source(r["source"]) not in _allow:
            drops["forbidden_source"] += 1
            continue
        hits = exclusion_hits(r)
        if any(kind in ("state", "leaf") for _, kind in hits):
            drops["di_public:state_or_leaf"] += 1
            continue
        if _gate is not None:
            from macjev.hardfam.contam import check_item
            verdict = check_item(r, gates=_gate)
            if verdict["drop"]:
                drops["contamination_gate"] += 1
                for reason in verdict["reasons"]:
                    drops[f"gate:{reason}"] += 1
                continue
        row = to_text_row(r, component)
        rk, sk = row_keys(row["state"], row["qtype"], row["ins"], row["options"])
        item = (json.dumps(row, ensure_ascii=False), rk, sk, row["n_tok"]["rwkv"]["state"] + row["n_tok"]["rwkv"]["ins"]
                + sum(row["n_tok"]["rwkv"]["opts"]), row["category"], row["qtype"], row["license"], row["lang"],
                row["soft"] is not None)
        if hits:
            pending.append((item, [h for h, _ in hits]))
        else:
            kept.append(item)
    return kept, pending, dict(drops)


# --------------------------------------------------------------------------------------------------------- main side
def run_ingest(name: str, records: Iterable[dict], *, component: str, origin: dict, workers: int = 8,
               use_gates: bool = True, batch: int = 200, note: str = "", allow_forbidden: tuple = ()) -> dict:
    """`allow_forbidden`: names of the never-train list that this one source may carry (an explicit, recorded
    exception: e.g. the official training part of a benchmark whose repo is otherwise banned as a whole)."""
    out_dir = INGEST / name
    out_dir.mkdir(parents=True, exist_ok=True)
    base = pool_keys(workers)
    seen = set(base["rows"]) | earlier_ingest_keys(skip=name)
    heldout = base["heldout_states"]
    st, cat, new_keys, pending_all = collections.Counter(), collections.Counter(), set(), []
    t0 = time.time()

    def batches():
        buf = []
        for r in records:
            st["candidates"] += 1
            buf.append(r)
            if len(buf) >= batch:
                yield buf, component
                buf = []
        if buf:
            yield buf, component

    def accept(item, fo):
        line, rk, sk, ntok, category, qtype, lic, lang, has_soft = item
        if sk is not None and sk in heldout:
            st["drop:heldout_state"] += 1
            return
        if rk in seen:
            st["drop:duplicate"] += 1
            return
        if ntok > MAX_RWKV_TOKENS:
            st["drop:too_long"] += 1
            return
        seen.add(rk)
        new_keys.add(rk)
        fo.write(line + "\n")
        st["kept"] += 1
        st["rwkv_tokens"] += ntok
        st[f"qtype:{qtype}"] += 1
        st[f"license:{lic}"] += 1
        st[f"lang:{lang}"] += 1
        st["soft_rows"] += 1 if has_soft else 0
        st["over_8192"] += 1 if ntok > 8192 else 0
        cat[category] += 1

    with mp.Pool(workers, initializer=_init, initargs=(use_gates, tuple(allow_forbidden))) as pool, \
            open(out_dir / "train.jsonl", "w", encoding="utf-8") as fo:
        for i, (kept, pending, drops) in enumerate(pool.imap(_work, batches(), chunksize=1)):
            for k, v in drops.items():
                st[f"drop:{k}"] += v
            for item in kept:
                accept(item, fo)
            pending_all.extend(pending)
            if i % 250 == 0:
                print(f"  [{name}] seen {st['candidates']:,}  kept {st['kept']:,}  {time.time() - t0:.0f}s", flush=True)
        # instruction / criterion matches: template strings (>= 20 rows of this source) do not drop a row
        freq = collections.Counter(h for _, hashes in pending_all for h in set(hashes))
        template = {h for h, c in freq.items() if c >= 20}
        for item, hashes in pending_all:
            if all(h in template for h in hashes):
                st["di_public:template_string_kept"] += 1
                accept(item, fo)
            else:
                st["drop:di_public:ins_or_crit"] += 1
    (out_dir / "keys.pkl").write_bytes(pickle.dumps(new_keys, protocol=4))
    manifest = {"name": name, "component": component, "origin": origin, "note": note, "format": "j5-text-v1",
                "gates": bool(use_gates), "forbidden_names_allowed": list(allow_forbidden), "seconds": round(time.time() - t0, 1),
                "counts": dict(sorted(st.items())), "categories": dict(cat.most_common())}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    drops = {k: v for k, v in st.items() if k.startswith("drop:") and not k.startswith("drop:gate:")}
    print(f"[{name}] candidates {st['candidates']:,} -> kept {st['kept']:,} "
          f"({st['rwkv_tokens'] / 1e6:.1f}M RWKV tokens) in {time.time() - t0:.0f}s | drops {drops}", flush=True)
    return manifest


def stable_fraction(key: str, salt: str = "") -> float:
    """Deterministic number in [0, 1) for sampling."""
    return int(hashlib.sha1((salt + key).encode("utf-8")).hexdigest()[:12], 16) / float(1 << 48)
