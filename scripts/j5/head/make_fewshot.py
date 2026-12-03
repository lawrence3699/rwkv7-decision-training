"""Worked examples for the few-shot prefix of the stock readout (j5head.predict.Predictor(fewshot=...)).

Source: the TRAINING sample of the head corpus only (never an evaluation split, never a Decision Index row: the corpus
is hash-deduplicated against the public suite). One set of K examples per question bucket (j5head.predict.fewshot_key):
true/false, 2-option choice, 3-5 options, 6+ options, score. Rules, all deterministic:
  - tasks built from public datasets only (no generated families), English, short material, exactly one right answer;
  - K different tasks per bucket; tasks whose TRAIN split belongs to a benchmark type the model is used for come first
    (PRIORITY), the rest are the bucket's most frequent tasks;
  - inside a task the example with the smallest text hash that fits;
  - the right answer is shown at a different position from example to example: second, first, last, middle (choices are
    re-ordered for that; true/false keeps its order and alternates true / false; score examples have different answers).

    python scripts/j5/head/make_fewshot.py --corpus data/pool-j5/head-corpus-v3/mini.jsonl --out data/pool-j5/fewshot/fewshot-v1.json
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from j5head.layout import text_hash  # noqa: E402
from j5head.predict import fewshot_key  # noqa: E402

FAMILIES = {"language", "knowledge", "arts", "public", "breadth:lemon", "breadth:text", "breadth:qa", "breadth:grounding",
            "breadth:judging", "breadth:code", "breadth:support", "breadth:safety"}
PRIORITY = ["v4A_winogrande_fill", "lemon/alisawuffles/WANLI", "classA_gsm8k_numeric_choice", "v4A_caption_matching",
            "v4fam_crux_type", "v4A_isarcasm"]

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=4); ap.add_argument("--max-state-chars", type=int, default=500)
ap.add_argument("--max-ins-chars", type=int, default=220); ap.add_argument("--max-options-chars", type=int, default=400)
a = ap.parse_args()

cand = collections.defaultdict(lambda: collections.defaultdict(list))      # bucket -> task -> candidates
for line in open(a.corpus, encoding="utf-8"):
    r = json.loads(line)
    if len(r["state"]) > a.max_state_chars:
        continue
    for q in r["questions"]:
        if q.get("family") not in FAMILIES or q.get("lang") not in (None, "en") or len(q.get("gold") or []) != 1:
            continue
        if len(q["ins"]) > a.max_ins_chars or sum(len(o) for o in q["options"]) > a.max_options_chars:
            continue
        if not all(ord(c) < 128 for c in r["state"] + q["ins"] + "".join(q["options"])):
            continue                                                         # plain English text only
        cand[fewshot_key(q)][q["category"]].append((text_hash(r["rid"] + "|" + str(q["id"])), r, q))

out = {"source": a.corpus, "k": a.k, "rule": __doc__.split("Rules, all deterministic:")[1].split("\n\n")[0].strip(), "buckets": {}}
for key in ("noul", "choice|2", "choice|3-5", "choice|6+", "score"):
    tasks = cand.get(key, {})
    order = [t for t in PRIORITY if t in tasks] + sorted((t for t in tasks if t not in PRIORITY), key=lambda t: (-len(tasks[t]), t))
    demos = []
    for task in order:
        if len(demos) == a.k:
            break
        j = len(demos)
        for _, r, q in sorted(tasks[task], key=lambda x: x[0]):
            n, gold = len(q["options"]), q["gold"][0]
            target = (j + 1) % 2 if n == 2 else min(n - 1, [1, 0, n - 1, n // 2][j % 4]) if key.startswith("choice") else None
            perm = None
            if key.startswith("choice"):                                     # put the right option at the target position
                rest = [i for i in range(n) if i != gold]
                perm = rest[:target] + [gold] + rest[target:]
            elif key == "noul" and gold != target:
                continue
            elif key == "score" and any(d["gold"] == gold for d in demos):
                continue
            demos.append({"task": task, "family": q["family"], "rid": r["rid"], "id": q["id"], "qtype": q["qtype"], "state": r["state"],
                          "ins": q["ins"], "options": q["options"], "gold": gold, "perm": perm})
            break
    out["buckets"][key] = demos
    print(f"{key:11s} {len(demos)} examples | tasks: {[d['task'] for d in demos]} | answer shown at: "
          f"{[(d['perm'].index(d['gold']) if d['perm'] else d['gold']) for d in demos]} of {[len(d['options']) for d in demos]}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", a.out)
