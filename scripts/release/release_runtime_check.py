"""The released runtime against the evaluated engine on the SAME weights, in two processes, so that the release
folder runs without the project's src/ and without the Decision Index kit.

    release_runtime_check.py project <model dir> <fixtures.jsonl> <n> <out.json>           (PYTHONPATH = project src)
    release_runtime_check.py release <release dir> <model dir> <fixtures.jsonl> <n> <out.json>   (PYTHONPATH = empty)
    release_runtime_check.py compare <a.json> <b.json> <out.json>

Requests: n fixture requests (our own held-out rows) turned into public `decide` calls (type / instructions /
criteria), plus three hand-written ones (JSON state, a score question with level descriptions, Chinese).
"""
import json, sys
from pathlib import Path

HAND = [
    ({"ticket": "My card was charged twice for order 1832.", "plan": "pro", "history": ["refund requested 2 days ago"]},
     {"q1": {"type": "choice", "instructions": "Which team should handle this?", "criteria": {"billing": "payments and refunds", "tech": "bugs and outages", "sales": None}},
      "q2": {"type": "noul", "instructions": "The customer is asking for a refund."},
      "q3": {"type": "score", "instructions": "How urgent is this?", "criteria": ["not urgent", {"label": "soon", "description": "within a day"}, "immediately"]}}),
    ("Deploy log: step 4 failed with exit code 137 after 2 retries. Memory limit 512 MiB.",
     {"a": {"type": "noul", "instructions": "The failure is an out-of-memory kill.", "criteria": {"true": "the log shows an OOM kill", "false": "another cause"}},
      "b": {"type": "choice", "instructions": "What should the agent do next?", "criteria": {"retry": None, "raise_memory_limit": None, "roll_back": None, "ask_human": None}}}),
    ([{"role": "user", "content": "把明天下午三点的会改到周五"}, {"role": "tool", "content": "calendar: 周五 15:00 已有安排"}],
     {"x": {"type": "choice", "instructions": "下一步应该做什么？", "criteria": {"直接改期": None, "询问用户": "周五该时段有冲突时", "取消会议": None}}}),
]


def requests(fixtures, n):
    out = list(HAND)
    for line in list(open(fixtures, encoding="utf-8"))[:n]:
        r = json.loads(line)
        qs = {}
        for i, q in enumerate(r["questions"]):
            if q["qtype"] == "noul" and len(q["options"]) == 2:
                qs[f"q{i}"] = {"type": "noul", "instructions": q["ins"]}
            elif q["qtype"] == "score":
                qs[f"q{i}"] = {"type": "score", "instructions": q["ins"], "criteria": list(q["options"])}
            else:
                names = [f"o{j}" for j in range(len(q["options"]))]
                qs[f"q{i}"] = {"type": "choice", "instructions": q["ins"], "criteria": dict(zip(names, q["options"]))}
        out.append((r["state"], qs))
    return out


mode = sys.argv[1]
if mode == "compare":
    a, b = (json.load(open(p)) for p in sys.argv[2:4])
    worst, same, nq = 0.0, True, 0

    def walk(x, y):
        global worst, same, nq
        if isinstance(x, dict):
            if set(x) != set(y):
                same = False; return
            for k in x:
                walk(x[k], y[k])
        elif isinstance(x, float):
            worst = max(worst, abs(x - y))
        elif x != y:
            same = False

    for ra, rb in zip(a["answers"], b["answers"]):
        nq += len(ra); walk(ra, rb)
    b["project_modules"] = [m for m in (b.get("project_modules") or []) if m not in ("__main__", "__mp_main__")]   # the check script itself
    res = {"requests": len(a["answers"]), "questions": nq, "same_structure_and_choices": same and len(a["answers"]) == len(b["answers"]),
           "largest_probability_difference": worst, "release_loaded_project_modules": b.get("project_modules"),
           "release_modules_loaded_from_its_own_folder": len(b.get("release_modules") or []),
           "release_loaded_kit": b.get("kit"), "pass": bool(same and worst <= 1e-6 and not b.get("project_modules") and not b.get("kit"))}
    json.dump(res, open(sys.argv[4], "w"), indent=1)
    print(json.dumps(res)); sys.exit(0 if res["pass"] else 1)
if mode == "project":
    model, fixtures, n, out = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rwkv7_decision import _reference_engine
    e = _reference_engine()(model=model, readout=model + "/jev_readout.json", max_ans_tokens="8000")
    ans = [e(state=s, questions=q)[0]["answers"] for s, q in requests(fixtures, n)]
    json.dump({"answers": ans}, open(out, "w"))
else:
    rel, model, fixtures, n, out = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
    sys.path.insert(0, rel)
    import rwkv7_decision
    m = rwkv7_decision.Rwkv7Decision(model)
    ans = [m.decide(s, q)["answers"] for s, q in requests(fixtures, n)]
    mods = {k: str(getattr(v, "__file__", "")) for k, v in sys.modules.items() if getattr(v, "__file__", None)}
    ours = sorted(k for k, f in mods.items() if ("/jev-v4/src/" in f or "/jev-v4/scripts/" in f) and k not in ("__main__", "__mp_main__"))   # not this check itself
    kit = sorted(k for k, f in mods.items() if "/di/kit/" in f)
    json.dump({"answers": ans, "project_modules": ours, "kit": kit,
               "release_modules": sorted(k for k, f in mods.items() if f.startswith(str(Path(rel).resolve())))}, open(out, "w"))
print(mode, "ok", len(ans), "requests")
