"""Round-1 format search on the RWKV base model through the teacher's continuation API.

Same questions, many context layouts: each prompt is sent to /v1/batch/completions (many prompts in ONE request,
one request at a time), the model continues greedily for a few tokens, and the first option code it writes is
compared with the gold answer. The format with the most correct first answers wins.

    python3 -I scripts/j5/fmt/format_search.py sample            # draw the question sample (seeded)
    python3 -I scripts/j5/fmt/format_search.py run [--only f1,f2] [--limit N]
    python3 -I scripts/j5/fmt/format_search.py run --waves --parallel 4 --prune-from 384   # round-robin, early stop
    python3 -I scripts/j5/fmt/format_search.py report

No log-probs are available from the API: only the greedy continuation is scored.
Results are cached per format (results/<fmt>.jsonl) so a run can be stopped and resumed.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures, json, math, os, random, re, sys, time, urllib.request
from pathlib import Path

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else _HERE.parent   # copied flat into a shallow folder: no repo
CORPUS = ROOT / "data/pool-j5/head-corpus-v2"
OUT = Path(os.environ.get("FMT_OUT", ROOT / "runs/2026-11-23-format-search"))  # FMT_OUT=. when run from a copied folder
API = os.environ["RWKV_API"]  # the RWKV-7 completion endpoint used for the layout experiments (not public)
WAIT_MAX_H = float(os.environ.get("FMT_WAIT_MAX_H", "24"))  # give up after this many hours unreachable
BATCH = 64                    # server hard_max_bsz was 66 on 2026-11-23
CODES = [chr(ord("A") + i) for i in range(26)]

SYSTEM = ("System: You are a careful decision model. Read the material, then answer each question "
          "by choosing among its listed options.")
ACK = "Assistant: Understood."

_NL = re.compile(r"\n{2,}")
_WS = re.compile(r"\s*\n\s*")


def clean_block(t: str) -> str:
    return _NL.sub("\n", t.replace("\r\n", "\n").replace("\r", "\n")).strip()


def clean_line(t: str) -> str:
    return _WS.sub(" ", t.replace("\r", "\n")).strip()


def kv_material(state: str) -> str:
    """JSON object material -> 'key: value' lines (anything else is returned unchanged)."""
    s = state.strip()
    if not s.startswith("{"):
        return state
    try:
        d = json.loads(s)
    except Exception:
        return state
    if not isinstance(d, dict):
        return state
    lines = []
    for k, v in d.items():
        v = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        lines.append(f"{k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------- formats
# A format = layout of the part read once (preamble) + how each question block ends (cue).
CUES = {
    "answer":    ("{code}. {text}", "Assistant: <think></think>\nAnswer:", " "),
    "answer_nl": ("{code}. {text}", "Assistant: <think>\n</think>\nAnswer:", " "),
    "plain":     ("{code}. {text}", "Assistant:", " "),
    "paren":     ("({code}) {text}", "Assistant: <think></think>\n(", ""),
    "answeris":  ("{code}. {text}", "Assistant: <think></think>\nThe answer is", " "),
    "ans_nothink": ("{code}. {text}", "Assistant: Answer:", " "),
}


def qlist(ins: str) -> str:
    return "1. " + clean_line(ins)


def preamble(layout: str, mat: str, ins: str, system: bool = True) -> str:
    head = SYSTEM + "\n\n" if system else ""
    if layout == "old":
        return head + "User: Material:\n" + mat + "\n\n" + ACK + "\n\n"
    if layout == "qfirst":
        return head + "User: Questions:\n" + qlist(ins) + "\nMaterial:\n" + mat + "\n\n" + ACK + "\n\n"
    if layout == "twice":
        return (head + "User: Material:\n" + mat + "\n\n" + ACK + "\n\n" + "User: Questions:\n" + qlist(ins)
                + "\nMaterial again:\n" + mat + "\n\n" + ACK + "\n\n")
    raise ValueError(layout)


def qofirst_list(q) -> str:
    opts = [clean_line(o) for o in q["options"]]
    line = qlist(q["ins"])
    if len(opts) <= 10 and all(len(o) <= 60 for o in opts):
        # header order must not reveal the answer position: sort by text (code in layout.py uses a hash order)
        line += " (options: " + " | ".join(sorted(opts)) + ")"
    return line


def options_block(q, opt_fmt: str) -> str:
    return "".join("\n" + opt_fmt.format(code=CODES[p], text=clean_line(q["options"][src]))
                   for p, src in enumerate(q["perm"]))


def render(fmt: str, state: str, q) -> tuple[str, str]:
    """-> (prompt, cue name). Format names: '<layout>+<cue>' or an 'x_' special."""
    mat = clean_block(state)
    if fmt.startswith("x_"):
        name = fmt[2:]
        if name == "nosys":                       # qfirst+answer without the System line
            opt, tail, _ = CUES["answer"]
            pre = preamble("qfirst", mat, q["ins"], system=False)
            return pre + "User: " + clean_line(q["ins"]) + "\nOptions:" + options_block(q, opt) + "\n\n" + tail, "answer"
        if name == "kv":                          # qfirst+answer, JSON material as key: value lines
            opt, tail, _ = CUES["answer"]
            pre = preamble("qfirst", clean_block(kv_material(state)), q["ins"])
            return pre + "User: " + clean_line(q["ins"]) + "\nOptions:" + options_block(q, opt) + "\n\n" + tail, "answer"
        if name in ("oneturn_q", "oneturn_m"):    # no fake 'Understood.' turn: one user message
            opt, tail, _ = CUES["answer"]
            body = "User: "
            if name == "oneturn_q":
                body += "Question: " + clean_line(q["ins"]) + "\n\nMaterial:\n" + mat + "\n\n"
            else:
                body += "Material:\n" + mat + "\n\n"
            body += "Question: " + clean_line(q["ins"]) + "\nOptions:" + options_block(q, opt) + "\n\n" + tail
            return SYSTEM + "\n\n" + body, "answer"
        raise ValueError(fmt)
    layout, cue = fmt.split("+")
    opt, tail, _ = CUES[cue]
    if layout == "qofirst":
        pre = (SYSTEM + "\n\nUser: Questions:\n" + qofirst_list(q) + "\nMaterial:\n" + mat + "\n\n" + ACK + "\n\n")
    else:
        pre = preamble(layout, mat, q["ins"])
    return pre + "User: " + clean_line(q["ins"]) + "\nOptions:" + options_block(q, opt) + "\n\n" + tail, cue


ROUND1 = [f"{l}+{c}" for l in ("old", "qfirst", "qofirst", "twice") for c in ("answer", "answer_nl", "plain", "paren")]
ROUND1 += ["qfirst+answeris", "qfirst+ans_nothink", "x_nosys", "x_kv", "x_oneturn_q", "x_oneturn_m"]

_CODE = re.compile(r"^\s*\(?\s*([A-Z])(?![A-Za-z])")


def parse(cue: str, text: str) -> str | None:
    text = text.split("<EOD>")[0]          # the model often ends its turn right after the code: ' B<EOD>System'
    m = _CODE.match(text)
    return m.group(1) if m else None


def rescore(row: dict) -> dict:
    """Recompute code/pos/correct from the raw output (so a parser fix needs no new API calls)."""
    code = parse("", row["out"])
    pos = CODES.index(code) if code in CODES[: row["n_opt"]] else None
    return {**row, "code": code, "pos": pos, "correct": pos == row["gold_pos"]}


# ---------------------------------------------------------------- sample
def cmd_sample(args):
    rows = []
    with open(CORPUS / "s0_probe.jsonl") as f:
        for line in f:
            r = json.loads(line)
            q = r["questions"][0]
            if len(q["options"]) > 26 or q.get("n_tok_row", 0) > 4000 or len(q["gold"]) != 1:
                continue
            rows.append(r)
    rng = random.Random(20261123)
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["questions"][0]["category"]].append(r)
    for v in by_cat.values():
        rng.shuffle(v)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    picked, k = [], 0
    while len(picked) < args.n:
        added = False
        for c in cats:
            if k < len(by_cat[c]) and len(picked) < args.n:
                picked.append(by_cat[c][k]); added = True
        if not added:
            break
        k += 1
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sample.jsonl", "w") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} eligible, {len(by_cat)} categories -> {len(picked)} questions")


def load_sample():
    return [json.loads(l) for l in open(OUT / "sample.jsonl")]


# ---------------------------------------------------------------- api
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path: str, body: dict, timeout: float = 900) -> dict:
    # raw UTF-8 (not \uXXXX escapes): Chinese material costs half the bytes on the slow relay; gzip bodies are refused
    req = urllib.request.Request(API + path, data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    with _opener.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def reachable() -> bool:
    try:
        req = urllib.request.Request(API + "/v1/server/status")
        with _opener.open(req, timeout=10) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def wait_reachable():
    """The Tailscale link (relayed through the 'ali' DERP) drops out now and then: wait instead of failing."""
    t0 = time.time()
    while not reachable():
        if time.time() - t0 > WAIT_MAX_H * 3600:
            raise RuntimeError(f"server unreachable for {WAIT_MAX_H:g} h")
        print(f"  server unreachable, waiting ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(30)


MIN_SPLIT = 8


def complete(prompts: list[str], max_tokens: int = 3) -> list[str]:
    """One request for all prompts. On a flaky link a failed batch is split in half (down to MIN_SPLIT prompts);
    the smallest pieces are retried until the server has been unreachable for WAIT_MAX_H hours (wait_reachable raises)."""
    body = {"contents": prompts, "stream": False, "max_tokens": max_tokens, "temperature": 1.0, "top_k": 1,
            "top_p": 1.0, "alpha_presence": 0, "alpha_frequency": 0, "alpha_decay": 0.996, "stop": ["\n"]}
    attempt = 0
    while True:
        wait_reachable()
        try:
            # the relay moves roughly 1 KB/s per connection on bad stretches: allow for the bytes, not just the count
            d = post("/v1/batch/completions", body, timeout=60 + 2 * len(prompts) + sum(map(len, prompts)) / 400)
            out = [""] * len(prompts)
            for ch in d["choices"]:
                out[ch["index"]] = ch["message"]["content"]
            return out
        except Exception as e:  # noqa: BLE001
            attempt += 1
            if len(prompts) > MIN_SPLIT and attempt >= 2:
                print(f"  request of {len(prompts)} failed twice ({e!r}); splitting", flush=True)
                h = len(prompts) // 2
                return complete(prompts[:h], max_tokens) + complete(prompts[h:], max_tokens)
            wait = min(10 * attempt, 120)
            print(f"  request of {len(prompts)} failed ({e!r}); retry in {wait}s", flush=True)
            time.sleep(wait)


def complete_parallel(prompts: list[str], parts: int) -> list[str]:
    """Same prompts, same total load on the server (still <= BATCH in flight), but spread over `parts` connections:
    on the lossy relay one TCP stream stalls on retransmits while the others keep moving."""
    if parts <= 1 or len(prompts) <= MIN_SPLIT:
        return complete(prompts)
    size = math.ceil(len(prompts) / parts)
    pieces = [prompts[i:i + size] for i in range(0, len(prompts), size)]
    with concurrent.futures.ThreadPoolExecutor(len(pieces)) as ex:
        outs = list(ex.map(complete, pieces))
    return [t for o in outs for t in o]


def write_rows(f, items, outs):
    rows = []
    for (r, q, prompt, cue), text in zip(items, outs):
        code = parse(cue, text)
        pos = CODES.index(code) if code in CODES[: len(q["options"])] else None
        gold_pos = q["perm"].index(q["gold"][0])
        row = {"rid": r["rid"], "out": text, "code": code, "pos": pos, "gold_pos": gold_pos,
               "n_opt": len(q["options"]), "correct": pos == gold_pos, "chars": len(prompt)}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
    f.flush()
    return rows


def boot_hi(diffs: list[int], rng: random.Random, n_boot: int = 2000, q: float = 0.999) -> float:
    n = len(diffs)
    boots = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return boots[int(q * n_boot) - 1]


def prune_check(rdir, active, correct, invalid, min_n, pruned, bad_from=0, bad_rate=1.0):
    """Stop formats that are clearly worse than the current leader: paired bootstrap, one-sided 99.9% upper bound
    of (format - leader) below 0. Strict on purpose: ~20 formats are compared with whoever is ahead by luck."""
    if len(active) < 2:
        return
    common = sorted(set.intersection(*(set(correct[f]) for f in active)))
    # a format whose continuation is mostly not an option letter (e.g. the model opens <think>) is broken for the
    # readout, not unlucky: it may be stopped from `bad_from` shared questions instead of `min_n`
    early = bool(bad_from) and len(common) >= bad_from
    if len(common) < min_n and not early:
        return
    acc = {f: sum(correct[f][r] for r in common) / len(common) for f in active}
    best = max(acc, key=acc.get)
    rng = random.Random(len(common))
    for f in list(active):
        if f == best:
            continue
        diffs = [int(correct[f][r]) - int(correct[best][r]) for r in common]
        bad = sum(invalid[f][r] for r in common) / len(common)
        if len(common) < min_n and bad <= bad_rate:
            continue
        hi = boot_hi(diffs, rng)
        if hi < 0:
            active.remove(f)
            pruned[f] = {"n": len(common), "acc": round(acc[f], 4), "leader": best, "leader_acc": round(acc[best], 4),
                         "diff": round(sum(diffs) / len(diffs), 4), "hi999": round(hi, 4), "no_valid_code": round(bad, 4),
                         "at": time.strftime("%Y-%m-%d %H:%M")}
            print(f"  stop {f}: {acc[f]:.3f} vs leader {best} {acc[best]:.3f} on {len(common)} "
                  f"(99.9% upper bound {hi:+.3f}, no valid code {bad:.0%})", flush=True)
    (rdir / "pruned.json").write_text(json.dumps(pruned, indent=1) + "\n")


def run_waves(args, sample, fmts, rdir):
    """Round-robin: every format answers the same 64 questions before anyone moves on, so the ranking is fair at
    any moment and clearly worse formats can be stopped early to save the slow link."""
    pruned = json.loads((rdir / "pruned.json").read_text()) if (rdir / "pruned.json").exists() else {}
    active = [f for f in fmts if f not in pruned]
    correct, invalid = {}, {}
    for fmt in fmts:
        p = rdir / f"{fmt}.jsonl"
        rows = [rescore(json.loads(l)) for l in open(p)] if p.exists() else []
        correct[fmt] = {r["rid"]: r["correct"] for r in rows}
        invalid[fmt] = {r["rid"]: r["pos"] is None for r in rows}
    if args.prune_from:
        prune_check(rdir, active, correct, invalid, args.prune_from, pruned, args.bad_from, args.bad_rate)
    order = sample[:]
    random.Random(20261124).shuffle(order)
    n_waves = math.ceil(len(order) / BATCH)
    for w in range(n_waves):
        wave = order[w * BATCH:(w + 1) * BATCH]
        tw, sent = time.time(), 0
        for fmt in list(active):
            items = []
            for r in wave:
                if r["rid"] in correct[fmt]:
                    continue
                q = r["questions"][0]
                prompt, cue = render(fmt, r["state"], q)
                items.append((r, q, prompt, cue))
            if not items:
                continue
            tb = time.time()
            outs = complete_parallel([t[2] for t in items], args.parallel)
            with open(rdir / f"{fmt}.jsonl", "a") as f:
                for row in write_rows(f, items, outs):
                    sc = rescore(row)
                    correct[fmt][row["rid"]] = sc["correct"]
                    invalid[fmt][row["rid"]] = sc["pos"] is None
            chars = sum(len(t[2]) for t in items)
            sent += chars
            print(f"  wave {w + 1}/{n_waves} {fmt}: {len(items)} prompts, {chars:,} chars, {time.time() - tb:.1f}s",
                  flush=True)
        if sent:
            dt = time.time() - tw
            print(f"wave {w + 1}/{n_waves} done: {sent:,} chars in {dt:.0f}s ({sent / max(dt, 1e-9):,.0f} chars/s), "
                  f"{len(active)} formats active", flush=True)
        if args.prune_from:
            prune_check(rdir, active, correct, invalid, args.prune_from, pruned, args.bad_from, args.bad_rate)
    print(f"all waves done; {len(active)} formats ran to the end, {len(pruned)} stopped early", flush=True)


def cmd_run(args):
    sample = load_sample()
    if args.limit:
        sample = sample[: args.limit]
    fmts = args.only.split(",") if args.only else ROUND1
    rdir = OUT / (args.out or ("results" if not args.limit else f"results_pilot{args.limit}"))
    rdir.mkdir(parents=True, exist_ok=True)
    if args.waves:
        return run_waves(args, sample, fmts, rdir)
    for fmt in fmts:
        path = rdir / f"{fmt}.jsonl"
        done = {json.loads(l)["rid"] for l in open(path)} if path.exists() else set()
        todo = []
        for r in sample:
            if r["rid"] in done:
                continue
            q = r["questions"][0]
            prompt, cue = render(fmt, r["state"], q)
            todo.append((r, q, prompt, cue))
        if not todo:
            print(f"{fmt}: cached", flush=True); continue
        todo.sort(key=lambda t: len(t[2]))
        t0, chars = time.time(), 0
        with open(path, "a") as f:
            for i in range(0, len(todo), BATCH):
                chunk = todo[i:i + BATCH]
                tb = time.time()
                outs = complete_parallel([t[2] for t in chunk], args.parallel)
                print(f"  {fmt} batch {i // BATCH + 1}/{math.ceil(len(todo) / BATCH)}: {len(chunk)} prompts, "
                      f"{sum(len(t[2]) for t in chunk):,} chars, {time.time() - tb:.1f}s", flush=True)
                write_rows(f, chunk, outs)
                chars += sum(len(t[2]) for t in chunk)
        dt = time.time() - t0
        print(f"{fmt}: {len(todo)} prompts, {dt:.0f}s, {chars / max(dt, 1e-9):,.0f} chars/s", flush=True)


# ---------------------------------------------------------------- report
def cmd_report(args):
    sample = {r["rid"]: r for r in load_sample()}
    rdir = OUT / args.dir
    res = {}
    for p in sorted(rdir.glob("*.jsonl")):
        res[p.stem] = {r["rid"]: r for r in (rescore(json.loads(l)) for l in open(p))}
    pruned = json.loads((rdir / "pruned.json").read_text()) if (rdir / "pruned.json").exists() else {}
    stopped = {f: res.pop(f) for f in list(res) if f in pruned}
    common = set(sample)
    for v in res.values():
        common &= set(v)
    common = sorted(common)
    n = len(common)
    if not res or not n:
        print("no shared results yet"); return
    chance = sum(1 / len(sample[r]["questions"][0]["options"]) for r in common) / max(n, 1)
    rows = []
    for fmt, v in res.items():
        acc = sum(v[r]["correct"] for r in common) / n
        bad = sum(v[r]["pos"] is None for r in common) / n
        by = collections.defaultdict(list)
        for r in common:
            by[sample[r]["questions"][0]["qtype"]].append(v[r]["correct"])
        # position bias: share of answers on the first option vs share of gold on the first option
        first = sum(v[r]["pos"] == 0 for r in common) / n
        rows.append((acc, fmt, bad, {k: sum(x) / len(x) for k, x in by.items()}, first, sum(v[r]["chars"] for r in common)))
    rows.sort(reverse=True)
    best = rows[0][1]
    gold_first = sum(res[best][r]["gold_pos"] == 0 for r in common) / n
    rng = random.Random(0)
    lines = [f"questions: {n}   chance (1/options): {chance:.3f}   gold on option A: {gold_first:.3f}", "",
             "| format | correct | 95% range vs best | no valid code | choice | yes/no | score | picks A | prompt chars |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for acc, fmt, bad, by, first, chars in rows:
        diffs = [int(res[fmt][r]["correct"]) - int(res[best][r]["correct"]) for r in common]
        boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(400))
        ci = f"{boots[10]:+.3f}..{boots[389]:+.3f}" if fmt != best else "best"
        lines.append(f"| {fmt} | {acc:.3f} | {ci} | {bad:.3f} | {by.get('choice', math.nan):.3f} | "
                     f"{by.get('noul', math.nan):.3f} | {by.get('score', math.nan):.3f} | {first:.3f} | {chars:,} |")
    if stopped:
        lines += ["", "Stopped early (clearly worse than the leader at that point; one-sided 99.9% upper bound of the "
                  "paired difference below 0):", "",
                  "| format | questions then | correct | leader then | leader correct | diff | 99.9% upper bound | no valid code |",
                  "|---|---:|---:|---|---:|---:|---:|---:|"]
        for f, p in sorted(pruned.items(), key=lambda kv: -kv[1]["acc"]):
            lines.append(f"| {f} | {p['n']} | {p['acc']:.3f} | {p['leader']} | {p['leader_acc']:.3f} | "
                         f"{p['diff']:+.3f} | {p['hi999']:+.3f} | {p.get('no_valid_code', math.nan):.3f} |")
    txt = "\n".join(lines)
    print(txt)
    (rdir / "summary.md").write_text(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--n", type=int, default=1200)
    r = sub.add_parser("run"); r.add_argument("--only"); r.add_argument("--limit", type=int)
    r.add_argument("--out", help="results folder name under the run dir (default results / results_pilotN)")
    r.add_argument("--waves", action="store_true", help="round-robin all formats over the same 64 questions")
    r.add_argument("--parallel", type=int, default=1, help="split each 64-prompt group over this many connections")
    r.add_argument("--bad-from", type=int, default=0, help="with --prune-from: from this many shared questions, "
                   "also stop a clearly worse format whose answers are not a valid option code > --bad-rate of the time")
    r.add_argument("--bad-rate", type=float, default=0.3)
    r.add_argument("--prune-from", type=int, default=0, help="with --waves: stop clearly worse formats once this "
                                                              "many questions are shared (0 = never)")
    p = sub.add_parser("report"); p.add_argument("--dir", default="results")
    a = ap.parse_args()
    {"sample": cmd_sample, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
