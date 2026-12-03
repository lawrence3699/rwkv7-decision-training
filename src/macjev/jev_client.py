"""Jev 1.14 soft-label teacher client (decision D3: distil from TypeSafe Jev 1.14 via its public API, disclosed on the cards).

Request shape = TypeSafe systemone (same as the 2026-10-12 experiments' adapters.py):
  POST https://api.typesafe.ai/v1/systemone  {"model": "jev-1.14.0", "state": <object or str>, "questions": {name: {type, instructions, criteria}}}
  -> {"model", "usage", "answers": {name: {"choice", "probabilities", "confidence"} | {"noul"} | {"score", "probabilities"}}}
Design: up to 64 questions per request over ONE state (records sharing a state are grouped), each choice question is asked
in two option orders (canonical + reversed) and the two probability vectors are averaged (position-bias control), every
response is cached by request hash (data/jev-cache/<hh>/<hash>.json), and a throughput meter prints questions/s.
The key is never written to disk: export TYPESAFE_API_KEY in the shell that runs this.
Usage: PYTHONPATH=src .venv/bin/python -m macjev.jev_client --records a.jsonl [b.jsonl ...] --out soft.jsonl [--concurrency 8] [--dry-run] [--limit N]
Output lines: {"id", "soft": {name: p}, "teacher": "jev-1.14.0", "orders": 2, "issues": [...]} (noul -> {"true": p, "false": 1-p}).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = os.environ.get("TYPESAFE_URL", "https://api.typesafe.ai/v1/systemone")
MODEL = os.environ.get("JEV_MODEL", "jev-1.14.0")
CACHE = ROOT / "data" / "jev-cache"
MAX_Q = 64
# 10-25: set on HTTP 402 (organization out of API credits). Every remaining group then returns at once and writes nothing
# (a run once raced through 49K groups writing failure lines after the credits ran out); answered requests stay cached.
STOP = threading.Event()


def state_key(state) -> str:
    s = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def question_payload(q: dict, reverse: bool) -> dict:
    """macjev question {t, ins, crit} -> systemone question. choice: criteria dict in canonical or reversed key order."""
    t = q["t"]
    if t == "choice":
        items = list(q["crit"].items())
        if reverse:
            items = items[::-1]
        return {"type": "choice", "instructions": q.get("ins", ""), "criteria": {k: (v if v is not None else "") for k, v in items}}
    if t == "noul":
        return {"type": "noul", "instructions": q.get("ins", "")}
    if t == "score":
        return {"type": "score", "instructions": q.get("ins", ""), "criteria": list(q["crit"])}
    raise ValueError(t)


def body_key(body: dict) -> str:
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


def cache_path(body: dict, tag: str = "") -> Path:
    # sort_keys also sorts each choice question's criteria, so a reversed-order body hashes like the canonical one;
    # label_group passes tag="|order1" for exactly that case (10-25 fix: before it, all-choice chunks reused the
    # canonical answer as their "reversed" answer and the two-order average was a no-op)
    h = hashlib.sha256((body_key(body) + tag).encode()).hexdigest()
    return CACHE / h[:2] / f"{h}.json"


class Meter:
    def __init__(self):
        self.lock = threading.Lock(); self.t0 = time.time(); self.q = 0; self.req = 0; self.cached = 0; self.err = 0; self.in_tok = 0
        self.split = 0; self.too_big = 0

    def add(self, nq, cached=False, err=False, usage=None):
        with self.lock:
            self.q += nq; self.req += 1; self.cached += cached; self.err += err
            if isinstance(usage, dict):
                self.in_tok += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)

    def line(self):
        dt = max(time.time() - self.t0, 1e-6)
        return (f"req {self.req} (cached {self.cached}, errors {self.err}, splits {self.split}, too big {self.too_big}) questions {self.q} "
                f"-> {self.q/dt:.2f} q/s = {self.q/dt*3600:,.0f} q/h; input tokens {self.in_tok:,}")


def post(body: dict, key: str, timeout: int = 120) -> dict:
    import urllib.request
    data = json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request(URL, data=data, method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ask(body: dict, key: str | None, meter: Meter, dry: bool, retries: int = 4, tag: str = "", order: int = 0) -> dict:
    p = cache_path(body, tag)
    if p.exists():
        meter.add(len(body["questions"]), cached=True)
        return json.loads(p.read_text())
    if dry or not key:
        meter.add(len(body["questions"]))
        return {"dry_run": True, "answers": {}}
    last = None
    for attempt in range(retries + 1):
        try:
            data = post(body, key)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(data, ensure_ascii=False)); os.replace(tmp, p)
            meter.add(len(body["questions"]), usage=data.get("usage"))
            return data
        except Exception as e:  # noqa: BLE001 - network/API errors: back off and retry
            last = e
            code = getattr(e, "code", None)
            if code is not None and hasattr(e, "read"):   # HTTPError: keep the API's reason
                try:
                    detail = e.read()[:300].decode("utf-8", "replace")
                except Exception:  # noqa: BLE001
                    detail = ""
                last = RuntimeError(f"HTTP {code}: {detail}")
                # 10-25: Jev answers 400 max_tokens_exceeded when the request's input+output is over its limit (e.g. 64
                # questions x 151 options, or the longest 32k-context states) -> halve the question set instead of retrying
                if code == 400 and "max_tokens_exceeded" in detail:
                    return split_ask(body, key, meter, dry, retries, order)
                if code == 402:
                    if not STOP.is_set():
                        print(f"[fatal] HTTP 402 {detail[:200]} -- stopping; top up and re-run (answered requests are cached)",
                              file=sys.stderr, flush=True)
                    STOP.set()
                    meter.add(len(body["questions"]), err=True)
                    return {"error": "billing_error", "answers": {}}
                if 400 <= code < 500 and code not in (408, 409, 429):
                    break                                  # other client errors: a retry cannot help
            time.sleep(min(60, 2 ** attempt * 3))
    meter.add(len(body["questions"]), err=True)
    # reason only (status + start of the response body); the request and its Authorization header are never logged
    print(f"[error] {len(body['questions'])} questions, {type(last).__name__}: {str(last)[:300]}", file=sys.stderr, flush=True)
    return {"error": str(last), "answers": {}}



def split_ask(body: dict, key, meter: Meter, dry: bool, retries: int, order: int) -> dict:
    """Ask the two halves of a too-big request separately (recursively). Halves get their own cache slots, tagged by the
    option order, so an order-0 half never answers an order-1 half (their bodies can sort to the same JSON)."""
    names = list(body["questions"])
    if len(names) == 1:
        with meter.lock:
            meter.too_big += 1
        meter.add(1, err=True)
        print(f"[too big] 1 question over Jev's token limit even alone: {names[0]}", file=sys.stderr, flush=True)
        return {"error": "max_tokens_exceeded", "answers": {}}
    with meter.lock:
        meter.split += 1
    answers = {}
    half = len(names) // 2
    for part in (names[:half], names[half:]):
        sub = dict(body, questions={n: body["questions"][n] for n in part})
        answers.update(ask(sub, key, meter, dry, retries, tag=f"|o{order}|split", order=order).get("answers") or {})
    return {"answers": answers, "split": True}

def soft_from(answers: dict, name: str, q: dict) -> tuple[dict | None, list[str]]:
    a = answers.get(name)
    if not isinstance(a, dict):
        return None, ["missing_answer"]
    t = q["t"]
    if t == "choice":
        probs = a.get("probabilities")
        if not isinstance(probs, dict) or set(probs) != set(q["crit"]):
            return None, ["probability_keys_mismatch"]
        vals = {k: float(v) for k, v in probs.items()}
        s = sum(vals.values())
        if s <= 0 or abs(s - 1) > 0.03:
            return None, [f"probability_sum_{s:.3f}"]
        return {k: v / s for k, v in vals.items()}, []
    if t == "noul":
        v = a.get("noul")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= 1:
            return None, ["noul_invalid"]
        return {"true": float(v), "false": 1 - float(v)}, []
    probs = a.get("probabilities")
    if isinstance(probs, list):
        probs = {str(x.get("label", x.get("value"))): x.get("probability") for x in probs if isinstance(x, dict)}
    if not isinstance(probs, dict):
        return None, ["score_probabilities_missing"]
    names = [str(i) for i in range(len(q["crit"]))]
    try:
        vals = {n: float(probs.get(n, 0.0)) for n in names}
    except (TypeError, ValueError):
        return None, ["score_probability_not_numeric"]
    s = sum(vals.values())
    return ({k: v / s for k, v in vals.items()}, []) if s > 0 else (None, ["score_probability_sum_0"])


def needs_reorder(r: dict) -> bool:
    q = r["question"]
    return q["t"] == "choice" and len(q.get("crit") or {}) >= 2


def label_group(state, recs: list[dict], key, meter, dry, orders: int) -> list[dict]:
    """recs share one state; ask up to MAX_Q questions per request, in `orders` option orders, average."""
    out = []
    if STOP.is_set():
        return out
    for i in range(0, len(recs), MAX_Q):
        chunk = recs[i:i + MAX_Q]
        per_order = []
        first_key = None
        for o in range(orders):
            # extra orders only matter for choice questions (noul / score are identical in every order): 10-25
            sub = chunk if o == 0 else [r for r in chunk if needs_reorder(r)]
            if not sub:
                continue
            body = {"model": MODEL, "state": state,
                    "questions": {r["id"]: question_payload(r["question"], reverse=bool(o % 2)) for r in sub}}
            k = body_key(body)
            first_key = first_key or k
            # same sorted JSON as order 0 (an all-choice chunk) -> its own cache slot; a mixed chunk's choice-only
            # reversed body already differs, and its cache entry came from a real reversed request
            tag = f"|order{o}" if o and k == first_key else ""
            per_order.append(ask(body, key, meter, dry, tag=tag, order=o).get("answers") or {})
        for r in chunk:
            softs, issues = [], []
            for ans in per_order:
                s, iss = soft_from(ans, r["id"], r["question"])
                issues += iss
                if s is not None:
                    softs.append(s)
            if softs:
                keys = softs[0].keys()
                avg = {k: sum(s[k] for s in softs) / len(softs) for k in keys}
            else:
                avg = None
            out.append({"id": r["id"], "soft": avg, "teacher": MODEL, "orders": len(softs), "issues": issues})
    return [] if STOP.is_set() else out            # a group cut by a 402 is redone (from cache) on the next run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", required=True, help="macjev record jsonl files (state/question/id)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--orders", type=int, default=2, help="option orders per choice question (averaged)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="no network: group, count requests, print shapes")
    ap.add_argument("--report-every", type=int, default=50)
    args = ap.parse_args()
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key and not args.dry_run:
        sys.exit("TYPESAFE_API_KEY not set (export it in this shell; it is never written to disk)")
    groups: dict[str, tuple] = {}
    n = skipped_images = 0
    for f in args.records:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("split") == "test":
                    continue
                if r.get("images") or (r.get("meta") or {}).get("images"):
                    skipped_images += 1                        # Jev would see only the text: keep the hard label
                    continue
                k = state_key(r["state"])
                groups.setdefault(k, (r["state"], []))[1].append(r)
                n += 1
                if args.limit and n >= args.limit:
                    break
        if args.limit and n >= args.limit:
            break
    reqs = sum((len(v[1]) + MAX_Q - 1) // MAX_Q for v in groups.values())
    reqs += (args.orders - 1) * sum((sum(needs_reorder(r) for r in v[1]) + MAX_Q - 1) // MAX_Q for v in groups.values())
    print(f"records {n}, states {len(groups)}, requests {reqs} ({args.orders} orders), image records skipped {skipped_images}", flush=True)
    if args.dry_run and groups:
        st, recs = next(iter(groups.values()))
        print("example request:", json.dumps({"model": MODEL, "state": st, "questions": {recs[0]["id"]: question_payload(recs[0]["question"], False)}}, ensure_ascii=False)[:600])
    meter = Meter()
    done = 0
    with open(args.out, "a") as out, cf.ThreadPoolExecutor(max(1, args.concurrency)) as pool:
        futs = [pool.submit(label_group, st, recs, key, meter, args.dry_run, args.orders) for st, recs in groups.values()]
        for fut in cf.as_completed(futs):
            for row in fut.result():
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            if done % args.report_every == 0 or done == len(futs):
                out.flush()
                print(f"[{done}/{len(futs)} states] {meter.line()}", flush=True)
    print("THROUGHPUT", meter.line())
    if STOP.is_set():
        print("STOPPED: TypeSafe API credits ran out (HTTP 402); top up, then re-run the same command", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
