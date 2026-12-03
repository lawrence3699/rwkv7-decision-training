"""Jev 1.14 probability distributions for the questions of ft-corpus-v4 that only have a gold label (decision D3:
distilled through the public API, said so on the cards; DECISIONS 2026-11-29: at most 10 - 15 USD, dry run first).

    python scripts/j5/ft/jev_soft_v4.py select            # which questions, in three tiers; the client's record files
    python scripts/j5/ft/jev_soft_v4.py dry-run           # requests, tokens and USD per tier: NO network, NO key
    # after the user's go, with TYPESAFE_API_KEY exported in that shell (never written to disk):
    #   PYTHONPATH=src .venv/bin/python -m macjev.jev_client --records data/pool-j5/ft-corpus-v4/jev/records_T1.jsonl \
    #       [records_T2.jsonl ...] --out data/pool-j5/ft-corpus-v4/jev/soft.jsonl --concurrency 8
    python scripts/j5/ft/jev_soft_v4.py merge             # writes the distributions into core.jsonl (rule below)

Which questions. Single-choice and score questions of the training file without a teacher distribution, whose label
comes from a dataset or a person. Never: yes / no questions (not asked for), questions whose answer a program computed
(procedural sets, our generators, the hard-compute class: Jev gets those wrong and its distribution would teach the
mistake), questions with more than 12 options, materials above 3,000 tokens (the money goes to breadth).
    T1  the eight official training sets added in v4 (medical and science knowledge, maths, shopping relevance, ...)
    T2  the base pool: official training sets of benchmark families and our own task families with source labels
    T3  the two public mixes (decision-mix-large, lemon-mix)
    T4  OPTIONAL, not in the plan unless the user says so: the yes / no statements of two of the new sets, where the
        label is an annotator's reading rather than a fact (go_emotions emotion statements, M-ABSA opinion statements)
A question the October labelling already asked (data/jev-soft/all.jsonl) is not asked again: it has no distribution
in the pool because Jev's first choice was not the gold label, and asking again would pay for the same answer.

How it is asked: `macjev.jev_client`, unchanged. Questions that share a material go into one request (at most 64);
a choice question is asked in two option orders and the two answers are averaged; every response is cached.

Merge rule (the v4 rule): Jev's first choice equals the gold label -> its distribution becomes the training target
(`soft`, `soft_source = "jev-1.14"`); otherwise the gold label stays and nothing is taken from Jev. Reported next to
it: questions where Jev gave the gold label under 0.1 (label noise candidates) and where its top probability was
under 0.6 (hard examples).

Money. The estimate is fitted on the 329,419 cached responses of the v4 labelling (their `usage` against our stored
token counts: runs/2026-11-29-v4-corpus/jev_calibration.json) and priced at what that labelling cost: 16 - 18 USD for
its 4.2e8 input + output tokens, i.e. 0.038 - 0.043 USD per million. The API's price today is not known here: the
first minutes of the real run show the real usage, and the client stops by itself when the credits run out.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "src", ROOT / "scripts" / "j5", ROOT / "scripts" / "j5" / "head", ROOT / "scripts" / "j5" / "ft"):
    sys.path.insert(0, str(p))

import build_corpus_v4 as B                                           # noqa: E402

OUT = B.OUT / "jev"
CAL = ROOT / "runs/2026-11-29-v4-corpus/jev_calibration.json"
USD_PER_M = (0.038, 0.043)                                            # per million input + output tokens (v4 labelling, 2026-10)
MAX_OPTIONS, MAX_STATE_TOKENS, MAX_Q = 12, 3000, 64
T1 = ("medmcqa-train", "arc-train", "metamath-choice", "esci-more", "apibank-train", "mabsa-train", "winogrande-rest")
T3 = ("decision-mix-large", "lemon-mix")
T4 = ("goemotions-groups", "mabsa-train")
NEVER = ("procedural-choices", "procedural-typed", "jev-distill-v3", "gen-home-command", "gen-long-read")
TIERS = ("T1", "T2", "T3", "T4")
ASKED = ROOT / "data" / "jev-soft" / "all.jsonl"
PROGRAM = ("code", "program")                                         # label_method of rows whose answer a program computed
TEACHER = ("two_teacher", "teacher_single", "final_answer_check")       # ... and of rows of our own families that teachers labelled


def tier_of(q: dict) -> str | None:
    if q.get("soft") is not None or q["set"] in NEVER:
        return None
    if q["qtype"] == "noul":
        return "T4" if q["set"] in T4 else None
    if q["set"] == "goemotions-groups":
        return None
    if len(q["options"]) > MAX_OPTIONS or B.hard_compute(q["set"], q["category"], len(q["options"]), False):
        return None
    return "T1" if q["set"] in T1 else "T3" if q["set"] in T3 else "T2"


def crit_of(r: dict):
    """The criteria of a pool row, as the client sends them: names and descriptions from the rendered options."""
    names, opts, t = r["names"], r["options"], r["qtype"]
    desc = [o[len(n) + 2:] if o.startswith(n + ": ") else None for n, o in zip(names, opts)]
    if t == "choice":
        return dict(zip(names, desc))
    if t == "score":                                                  # rendered as "level 2: <description>"
        return [o[len(f"level {n}: "):] if o.startswith(f"level {n}: ") else o for n, o in zip(names, opts)]
    return None


def state_of(text: str):
    if text[:1] in "{[":
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def select() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    want, n_tier = {}, collections.Counter()
    skipped = collections.Counter()
    with open(B.OUT / "core.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for q in r["questions"]:
                t = tier_of(q)
                if t is None:
                    skipped["not_asked"] += 1
                elif r["n_tok_state"] > MAX_STATE_TOKENS:
                    skipped["material_over_3000_tokens"] += 1
                else:
                    want[q["id"]] = (t, q["set"], q["category"], r["n_tok_state"], q["n_tok_q"], len(q["options"]), q["qtype"], q["gold"])
    asked = set()
    if ASKED.exists():
        with open(ASKED, encoding="utf-8") as f:
            for line in f:
                i = line.find('"id": "'); j = line.find('"', i + 7)
                if line[i + 7:j] in want:
                    asked.add(line[i + 7:j])
    for k in asked:
        del want[k]
    skipped["asked_in_october_jev_disagreed_with_gold"] = len(asked)
    files = {t: open(OUT / f"records_{t}.jsonl", "w", encoding="utf-8") for t in TIERS}
    side = open(OUT / "names.jsonl", "w", encoding="utf-8")
    left = set(want)
    for name, path in B.SETS.items():
        if name in NEVER:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                i = line.find('"id": "'); j = line.find('"', i + 7)
                rid = line[i + 7:j]
                if rid not in left:
                    continue
                r = json.loads(line)
                if r["id"] not in left:
                    continue
                t = want[r["id"]][0]
                meta = r.get("meta") or {}
                how = meta.get("label_method") or (meta.get("source_meta") or {}).get("label_method")
                made_by_us = bool(B.v2.SYNTH.match(r.get("source") or ""))     # generated material: only teacher-written labels are asked
                if how in PROGRAM or (made_by_us and how not in TEACHER):
                    skipped["answer_computed_by_a_program"] += 1; del want[r["id"]]; left.discard(r["id"])
                    continue
                files[t].write(json.dumps({"id": r["id"], "split": "train", "state": state_of(r["state"]),
                                           "question": {"t": r["qtype"], "ins": r["ins"], "crit": crit_of(r)}}, ensure_ascii=False) + "\n")
                side.write(json.dumps({"id": r["id"], "names": r["names"], "gold": r["valid_idx"]}, ensure_ascii=False) + "\n")
                n_tier[t] += 1; left.discard(r["id"])
    for x in files.values():
        x.close()
    side.close()
    json.dump({k: list(v) for k, v in want.items()}, open(OUT / "selected.json", "w"))
    print(f"selected {dict(n_tier)} | not found in the pool {len(left)} | skipped {dict(skipped)} | {time.time() - t0:.0f}s")


def dry_run() -> None:
    cal = json.load(open(CAL))
    ci, co = cal["input"], cal["output"]
    want = json.load(open(OUT / "selected.json"))
    rep = {"price_usd_per_million_tokens": list(USD_PER_M), "calibration": cal["fit"], "tiers": {}}
    cum = collections.Counter()
    sys.path.insert(0, str(ROOT / "src"))
    from macjev import jev_client as J
    for t in TIERS:
        groups = collections.defaultdict(list)
        cached = 0
        with open(OUT / f"records_{t}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                groups[J.state_key(r["state"])].append(r["id"])
        n_req = tok_in = tok_out = n_q = 0
        by_set = collections.Counter()
        for ids in groups.values():
            st = want[ids[0]][3]
            for order in (0, 1):
                for k0 in range(0, len(ids), MAX_Q):                  # the client: chunks of 64, then the second order of a chunk's choice questions
                    chunk = ids[k0:k0 + MAX_Q] if order == 0 else [i for i in ids[k0:k0 + MAX_Q] if want[i][6] == "choice" and want[i][5] >= 2]
                    if not chunk:
                        continue
                    qtok = sum(want[i][4] for i in chunk)
                    n_choice = sum(want[i][6] == "choice" for i in chunk); n_score = sum(want[i][6] == "score" for i in chunk)
                    n_noul = len(chunk) - n_choice - n_score
                    t_in = ci["state"] * st + ci["question_tokens"] * qtok + ci["per_question"] * len(chunk) + ci["per_request"]
                    t_out = (co["per_choice"] * n_choice + co["per_score"] * n_score + co["per_noul"] * n_noul
                             + co["per_choice_option"] * sum(want[i][5] for i in chunk if want[i][6] == "choice")
                             + co["per_score_option"] * sum(want[i][5] for i in chunk if want[i][6] == "score"))
                    n_req += 1; tok_in += t_in; tok_out += max(0.0, t_out)
                    for i in chunk:
                        by_set[want[i][1]] += (t_in + max(0.0, t_out)) / len(chunk)
            n_q += len(ids)
        total = tok_in + tok_out
        cum["q"] += n_q; cum["req"] += n_req; cum["tok"] += total
        rep["tiers"][t] = {"questions": n_q, "materials": len(groups), "requests": n_req, "input_tokens": round(tok_in), "output_tokens": round(tok_out),
                           "usd": [round(total / 1e6 * p, 2) for p in USD_PER_M],
                           "cumulative": {"questions": cum["q"], "requests": cum["req"], "tokens": round(cum["tok"]),
                                          "usd": [round(cum["tok"] / 1e6 * p, 2) for p in USD_PER_M]},
                           "tokens_by_set": {k: round(v) for k, v in by_set.most_common()}}
        print(f"{t}{' (optional)' if t == 'T4' else ''}: {n_q:>7,} questions, {len(groups):>7,} materials, {n_req:>7,} requests, {tok_in / 1e6:6.1f}M input + {tok_out / 1e6:5.1f}M output tokens "
              f"-> {total / 1e6 * USD_PER_M[0]:.2f} - {total / 1e6 * USD_PER_M[1]:.2f} USD | so far {cum['tok'] / 1e6 * USD_PER_M[0]:.2f} - {cum['tok'] / 1e6 * USD_PER_M[1]:.2f} USD")
        for k, v in by_set.most_common(8):
            print(f"      {k:22s} {v / 1e6:6.2f}M tokens")
    json.dump(rep, open(OUT / "dry_run.json", "w"), indent=1)
    print(f"written: {OUT / 'dry_run.json'}  (no request was sent)")


def merge(soft_file: str) -> None:
    names = {}
    with open(OUT / "names.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line); names[d["id"]] = (d["names"], d["gold"])
    soft, st = {}, collections.Counter()
    with open(soft_file, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] not in names:
                st["answer_for_an_unknown_id"] += 1; continue
            if not d.get("soft"):
                st["no_distribution_returned"] += 1; continue
            nm, gold = names[d["id"]]
            if set(d["soft"]) != set(nm):
                st["option_names_differ"] += 1; continue
            p = [float(d["soft"][n]) for n in nm]
            top = max(range(len(p)), key=p.__getitem__)
            st["answered"] += 1
            st["hard_example_top_under_0.6"] += p[top] < 0.6
            st["gold_under_0.1"] += max(p[g] for g in gold) < 0.1
            if top in gold:
                soft[d["id"]] = p; st["agrees_with_gold"] += 1
            else:
                st["disagrees_gold_kept"] += 1
    src, tmp = B.OUT / "core.jsonl", B.OUT / "core.jsonl.tmp"
    with open(src, encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            for q in r["questions"]:
                p = soft.get(q["id"])
                if p is not None and q.get("soft") is None:
                    q["soft"], q["soft_source"] = p, "jev-1.14"; st["questions_given_a_distribution"] += 1
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(src)
    Path(str(src) + ".offsets.npy").unlink(missing_ok=True)
    rep = {"soft_file": soft_file, **dict(st), "agreement": round(st["agrees_with_gold"] / max(1, st["answered"]), 4),
           "sha256_core": hashlib.sha256(open(src, "rb").read()).hexdigest(), "merged": time.strftime("%F %T")}
    json.dump(rep, open(OUT / "merge_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "dry-run", "merge"])
    ap.add_argument("--soft", default=str(OUT / "soft.jsonl"))
    a = ap.parse_args()
    {"select": select, "dry-run": dry_run, "merge": lambda: merge(a.soft)}[a.step]()
