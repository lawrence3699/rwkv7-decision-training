"""Adapters that turn downloaded Hugging Face datasets into J5 text-pool rows (data/pool-j5/ingest/<name>/).

    python scripts/j5/ingest_sources.py jevdistill | proc_typed | proc_choices | dml | lemon  [--limit N] [--workers 6]

Every adapter only reads the upstream TRAIN split, yields records in the ``macjev.schema`` shape and hands them to
``ingest_lib.run_ingest`` (licence whitelist, Decision Index public-suite hashes, contamination gates, dev / cal
isolation, duplicates). What an adapter itself skips is counted in ``origin["adapter_skips"]`` of the manifest.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_lib as L  # noqa: E402

DL = L.ROOT / "data/_dl/hf"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def sid(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def state_obj(text):
    """A serialized JSON object / list becomes the object (so its strings are checked one by one); prose stays."""
    if isinstance(text, str) and text[:1] in "{[":
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def state_text(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def record(*, rid, group, source, category, lang, licence, state, qtype, ins, crit, valid, soft, meta):
    return {"id": rid, "group_id": group, "split": "train", "source": source, "category": category, "lang": lang,
            "license": licence, "provenance": {}, "state": state, "question": {"t": qtype, "ins": ins, "crit": crit},
            "label": {"valid": valid, "soft": soft}, "meta": meta}


def noul_label(p):
    """P(true) -> (valid, soft)."""
    p = min(1.0, max(0.0, float(p)))
    soft = {"false": 1.0 - p, "true": p} if 0.001 < p < 0.999 else None
    return (["true"] if p >= 0.5 else ["false"]), soft


def iter_parquet(path, columns=None, batch=4096):
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=batch, columns=columns):
        yield from b.to_pylist()


# ============================================================================================ 1. Jev distill corpus
JD = DL / "ericlewis__jev-distill-corpus-v3-typed-decisions"
JD_SOURCE = "ericlewis/jev-distill-corpus-v3-typed-decisions (SargeDev/jev-distill-corpus-v3)"
JD_SOFT = {"yuri_v3": "jev-1.13-thirdparty", "yuri_v1": "teacher-32b-thirdparty", "openjev_v2": "openjev-v2"}
JD_V1_KEEP = 1.0           # yuri_v1 (memory relevance, 137,203 decisions): every upstream target is [0.5, 0.5], so the
                           # uniform-target filter below removes the whole stream; no cap needed
JD_OPENJEV_MAX_Q = 6       # pixel / board records carry up to 432 near-identical questions


def jevdistill(skips, limit=None):
    prov = pq.read_table(JD / "provenance/train.parquet", columns=["domain", "source", "family"]).to_pylist()
    stream, family = {}, {}
    for r in prov:
        if stream.setdefault(r["domain"], r["source"]) != r["source"]:
            raise SystemExit(f"domain {r['domain']} belongs to two streams")
        family[r["domain"]] = r["family"]
    del prov
    n = 0
    for path in sorted(glob.glob(str(JD / "all/train-*.parquet"))):
        for r in iter_parquet(path, ["id", "workflow", "split", "state", "questions", "gold"]):
            if r["split"] != "train":
                skips["not_train"] += 1
                continue
            n += 1
            if limit and n > limit:
                return
            wf = r["workflow"]
            src = stream.get(wf)
            if src is None:
                skips["unknown_stream"] += 1
                continue
            if src == "yuri_v1" and L.stable_fraction(r["id"], "jd-v1") >= JD_V1_KEEP:
                skips["yuri_v1_capped"] += 1
                continue
            qs, gold = json.loads(r["questions"]), json.loads(r["gold"])
            qids = list(qs)
            if src == "openjev_v2" and len(qids) > JD_OPENJEV_MAX_Q:
                qids = sorted(qids, key=lambda q: L.stable_fraction(r["id"] + q, "jd-oj"))[:JD_OPENJEV_MAX_Q]
                skips["openjev_extra_questions"] += len(qs) - len(qids)
            state = state_obj(r["state"])
            lang = L.guess_lang(state_text(state))
            for qid in qids:
                q, g = qs[qid], gold[qid]
                t, crit, probs = q["type"], q.get("criteria"), g.get("probabilities") or {}
                if t == "choice":
                    names = [str(k) for k in crit]
                    crit = {str(k): v for k, v in crit.items()}
                elif t == "noul":
                    names = ["false", "true"]
                    crit = {"false": (crit or {}).get("false"), "true": (crit or {}).get("true")}
                else:
                    names = [str(i) for i in range(len(crit))]
                if set(probs) != set(names):
                    skips["bad_probabilities"] += 1
                    continue
                soft, valid = L.soft_dict(names, [probs[k] for k in names])
                if valid is None:
                    skips["uniform_or_bad_target"] += 1
                    continue
                yield record(rid=f"jd:{r['id']}:{qid}", group=f"jd:{r['id']}", source=JD_SOURCE,
                             category=f"jevdistill/{family.get(wf, 'x')}/{wf}", lang=lang, licence="apache-2.0",
                             state=state, qtype=t, ins=q["instructions"], crit=crit, valid=valid, soft=soft,
                             meta={"soft_source": JD_SOFT[src] if soft is not None else JD_SOFT[src] + ":hard",
                                   "stream": src, "qid": qid})


# ===================================================================================== 2. procedural typed decisions
PT = DL / "tasksource__procedural-typed-decisions"
PT_PER_TASK = 5000         # records per task (18 tasks x 20,000 available)


def proc_typed(skips, limit=None):
    n = 0
    seen_task = collections.Counter()
    for path in sorted(glob.glob(str(PT / "all/train-*.parquet"))):
        for r in iter_parquet(path, ["id", "task", "level", "state", "questions", "answers"]):
            n += 1
            if limit and n > limit:
                return
            if L.stable_fraction(str(r["id"]), "pt") >= PT_PER_TASK / 20000.0:
                skips["capped"] += 1
                continue
            seen_task[r["task"]] += 1
            state = state_obj(r["state"])
            qs, ans = json.loads(r["questions"]), json.loads(r["answers"])
            for qid, q in qs.items():
                a, t, crit = ans.get(qid) or {}, q["type"], q.get("criteria")
                probs = a.get("probabilities") or {}
                if t == "choice":
                    crit = {str(k): v for k, v in crit.items()} if isinstance(crit, dict) else {str(k): None for k in crit}
                    names = list(crit)
                    soft, valid = L.soft_dict(names, [probs.get(k, 0.0) for k in names])
                    if valid is None and a.get("choice") in names:
                        soft, valid = None, [a["choice"]]
                elif t == "score":
                    names = [str(i) for i in range(len(crit))]
                    soft, valid = L.soft_dict(names, [probs.get(k, 0.0) for k in names])
                else:
                    if a.get("noul") is None:
                        skips["no_answer"] += 1
                        continue
                    valid, soft = noul_label(a["noul"])
                if valid is None:
                    skips["uniform_or_bad_target"] += 1
                    continue
                yield record(rid=f"pt:{r['id']}:{qid}", group=f"pt:{r['id']}",
                             source="tasksource/procedural-typed-decisions", category=f"procedural/{r['task']}",
                             lang="en", licence="apache-2.0", state=state, qtype=t, ins=q["instructions"], crit=crit,
                             valid=valid, soft=soft, meta={"level": r["level"], "qid": qid, "label_method": "program"})


# ============================================================================================= 3. procedural choices
PC = DL / "reasoning-core__procedural-choices"
PC_INS = ("Which option is the correct answer to the problem?", "Select the correct answer.",
          "Solve the problem and pick the right option.", "Which of the options answers the problem correctly?",
          "Choose the option that is the correct result.", "What is the answer? Pick one option.")
PC_PER_TASK = 1500


def proc_choices(skips, limit=None):
    n = 0
    per = collections.Counter()
    for sub in ("reasoning_core", "reasoning_gym"):
        for r in iter_parquet(PC / sub / "train.parquet"):
            n += 1
            if limit and n > limit:
                return
            opts = [str(o) for o in r["options"]]
            if len(set(opts)) != len(opts) or not 2 <= len(opts) <= 26 or r["label"] is None:
                skips["bad_options"] += 1
                continue
            key = f"{sub}/{r['task']}"
            if per[key] >= PC_PER_TASK:
                skips["capped"] += 1
                continue
            per[key] += 1
            rid = str(r["id"]) if r.get("id") is not None else sid(r["prompt"])
            f = L.stable_fraction(rid, "pc")
            if f < 0.5 and max(len(o) for o in opts) <= 60:            # the answers themselves are the option names
                crit, valid = {o: None for o in opts}, [opts[int(r["label"])]]
            else:                                                       # lettered options
                crit, valid = {LETTERS[i]: o for i, o in enumerate(opts)}, [LETTERS[int(r["label"])]]
            yield record(rid=f"pc:{sub}:{rid}", group=f"pc:{sub}:{rid}", source=f"reasoning-core/procedural-choices ({sub})",
                         category=f"procedural-choices/{sub}/{r['task']}", lang="en", licence="cc-by-4.0",
                         state=r["prompt"], qtype="choice", ins=PC_INS[int(f * 1e6) % len(PC_INS)], crit=crit,
                         valid=valid, soft=None, meta={"level": r["level"], "label_method": "program"})


# ============================================================================================== 4. decision-mix-large
DML = DL / "paulprt__decision-mix-large"
DML_PER_TASK = 1500        # examples per task (an example keeps all of its 1-4 questions)


def dml_tasks():
    """task -> (rate, licence, source string) for the tasks we may train on; the rest with the reason."""
    tasks = json.loads((DML / "meta/tasks.json").read_text())
    use, refused = {}, {}
    for name, t in tasks.items():
        n_train = (t.get("counts") or {}).get("train", 0)
        srcs = ", ".join(t.get("sources") or [])
        lic = L.normalise_licence(str(t.get("license")))
        fam = L.di_family(name, srcs)
        if not n_train:
            refused[name] = "no train rows (held-out task)"
        elif lic is None:
            refused[name] = f"licence {t.get('license')}"
        elif fam:
            refused[name] = f"Decision Index family: {fam}"
        elif L.forbidden_source(name + " " + srcs):
            refused[name] = f"forbidden source: {L.forbidden_source(name + ' ' + srcs)}"
        else:
            use[name] = (min(1.0, DML_PER_TASK / n_train), lic, f"paulprt/decision-mix-large:{name} ({srcs})",
                         t.get("domain") or "x")
    return use, refused


def dml(skips, limit=None, origin=None):
    use, refused = dml_tasks()
    if origin is not None:
        origin["tasks_used"], origin["tasks_refused"] = len(use), refused
    n = 0
    for si, path in enumerate(sorted(glob.glob(str(DML / "data/train-*.parquet")))):
        pf = pq.ParquetFile(path)
        base = 0
        for b in pf.iter_batches(batch_size=8192, columns=["task", "example"]):
            tasks = b.column("task").to_pylist()
            pick = []
            for i, t in enumerate(tasks):
                u = use.get(t)
                if u is None:
                    skips["task_refused"] += 1
                elif L.stable_fraction(f"{si}:{base + i}", "dml") >= u[0]:
                    skips["capped"] += 1
                else:
                    pick.append(i)
            base += len(tasks)
            if not pick:
                continue
            ex = b.column("example").take(pick).to_pylist()
            for i, raw in zip(pick, ex):
                n += 1
                if limit and n > limit:
                    return
                task = tasks[i]
                _, lic, source, domain = use[task]
                e = json.loads(raw)
                state = e["state"]
                if isinstance(state, list):
                    state = "\n".join(str(x) for x in state)
                elif isinstance(state, dict):
                    state = json.loads(json.dumps(state, sort_keys=True))
                gid = f"dml:{sid(task, state_text(state))}"
                lang = L.guess_lang(state_text(state))
                for qid, q in e["questions"].items():
                    t, crit, lab = q["type"], q.get("criteria"), q.get("label")
                    soft = None
                    try:
                        if t == "noul":
                            valid, soft = noul_label(lab)
                            crit = None
                        elif t == "choice":
                            crit = {str(k): v for k, v in crit.items()} if isinstance(crit, dict) else {str(k): None for k in crit}
                            valid = [str(x) for x in lab] if isinstance(lab, list) else [str(lab)]
                        else:
                            crit = [str(c) for c in crit]
                            valid = [str(crit.index(str(lab)))]
                    except (TypeError, ValueError, AttributeError):
                        skips["bad_label"] += 1
                        continue
                    yield record(rid=f"{gid}:{qid}", group=gid, source=source, category=f"dml/{domain}/{task}", lang=lang,
                                 licence=lic, state=state, qtype=t, ins=q["instructions"], crit=crit, valid=valid,
                                 soft=soft, meta={"qid": qid, "label_method": "source"})


# ======================================================================================================= 5. Lemon mix
LM = DL / "inclusionAI__LemonDecider-Decision-Mix"
LM_PER_UPSTREAM = 4000


def lemon(skips, limit=None, origin=None):
    per = collections.Counter()
    refused = collections.Counter()
    n = 0
    with open(LM / "train.jsonl", encoding="utf-8") as fd, open(LM / "row_licenses.jsonl", encoding="utf-8") as fl:
        for line, lline in zip(fd, fl):
            n += 1
            if limit and n > limit:
                break
            lic_row = json.loads(lline)
            up = str(lic_row["upstream_dataset"])
            if lic_row.get("license_use") != "commercial":
                skips["licence_not_commercial"] += 1
                continue
            lic = L.normalise_licence(str(lic_row.get("license")))
            if lic is None:
                skips["licence_not_whitelisted"] += 1
                refused[f"{up}: licence {lic_row.get('license')}"] += 1
                continue
            if up == "tasksource/procedural-typed-decisions":
                skips["taken_from_its_own_repo"] += 1
                continue
            fam = L.di_family(up, lic_row.get("config"))
            if fam or L.forbidden_source(up):
                skips["di_family_or_forbidden"] += 1
                refused[f"{up}: Decision Index family {fam or L.forbidden_source(up)}"] += 1
                continue
            if per[up] >= LM_PER_UPSTREAM:
                skips["capped"] += 1
                continue
            r = json.loads(line)
            if r["id"] != lic_row["id"]:
                raise SystemExit(f"licence file out of step at row {n}")
            q, target, lab = r["question"], r["target"], r["label"]
            t, crit = q["type"], q.get("criteria")
            try:
                if t == "noul":
                    names = ["false", "true"]
                    crit = {"false": (crit or {}).get("false"), "true": (crit or {}).get("true")} if crit else None
                    if isinstance(target, list):
                        soft, valid = L.soft_dict(names, target)
                    else:
                        valid, soft = noul_label(1.0 if target is True else 0.0 if target is False else target)
                elif t == "choice":
                    crit = {str(k): v for k, v in crit.items()}
                    names = list(crit)
                    if isinstance(target, list):
                        soft, valid = L.soft_dict(names, target)
                    else:
                        soft, valid = None, [str(target)]
                else:
                    crit = [str(c) for c in crit]
                    names = [str(i) for i in range(len(crit))]
                    if isinstance(target, list):
                        soft, valid = L.soft_dict(names, target)
                    else:
                        soft, valid = None, [str(int(lab))]
            except (TypeError, ValueError, AttributeError):
                valid = None
            if valid is None:
                skips["uniform_or_bad_target"] += 1
                continue
            per[up] += 1
            state = state_obj(r["state"])
            gid = f"lm:{sid(up, state_text(state))}"
            yield record(rid=f"lm:{r['id']}", group=gid, source=f"inclusionAI/LemonDecider-Decision-Mix:{up}",
                         category=f"lemon/{up}", lang=L.guess_lang(state_text(state)), licence=lic, state=state, qtype=t,
                         ins=q["instructions"], crit=crit, valid=valid, soft=soft,
                         meta={"config": lic_row.get("config"), "label_method": "source",
                               **({"soft_source": "source-annotators"} if soft is not None else {})})
    if origin is not None:
        origin["upstreams_used"] = len(per)
        origin["refused_upstreams"] = dict(refused.most_common())


ADAPTERS = {
    "jevdistill": dict(fn=jevdistill, component="jev_distill_3p", name="jev-distill-v3",
                       origin={"repo": "ericlewis/jev-distill-corpus-v3-typed-decisions", "split": "train",
                               "license": "apache-2.0", "upstream": "SargeDev/jev-distill-corpus-v3",
                               "labels": "yuri_v3 = Jev 1.13 soft labels via OpenRouter (third party); yuri_v1 = a 32B "
                                         "teacher; openjev_v2 = ZefanCai/Open-Jev (CC0)",
                               "attribution": "credit SargeDev/jev-distill-corpus-v3 on model cards"}),
    "proc_typed": dict(fn=proc_typed, component="procedural", name="procedural-typed",
                       origin={"repo": "tasksource/procedural-typed-decisions", "split": "train", "license": "apache-2.0",
                               "labels": "computed by the generator program"}),
    "proc_choices": dict(fn=proc_choices, component="procedural", name="procedural-choices",
                         origin={"repo": "reasoning-core/procedural-choices", "split": "train", "license": "cc-by-4.0",
                                 "labels": "computed by the generator program"}),
    "dml": dict(fn=dml, component="breadth_mix", name="decision-mix-large",
                origin={"repo": "paulprt/decision-mix-large", "split": "train", "license": "per task",
                        "labels": "source labels (no model labels)", "per_task_cap": DML_PER_TASK}),
    "lemon": dict(fn=lemon, component="breadth_mix", name="lemon-mix",
                  origin={"repo": "inclusionAI/LemonDecider-Decision-Mix", "split": "train",
                          "license": "per row (row_licenses.jsonl), commercial only", "labels": "source labels",
                          "per_upstream_cap": LM_PER_UPSTREAM}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=sorted(ADAPTERS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N upstream records (smoke test)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-gates", action="store_true")
    a = ap.parse_args()
    ad = ADAPTERS[a.which]
    origin = dict(ad["origin"])
    skips = collections.Counter()
    origin["adapter_skips"] = skips
    kw = {"origin": origin} if a.which in ("dml", "lemon") else {}
    m = L.run_ingest(a.name or ad["name"], ad["fn"](skips, a.limit, **kw), component=ad["component"], origin=origin,
                     workers=a.workers, use_gates=not a.no_gates)
    print("adapter skips:", dict(skips))
    return m


if __name__ == "__main__":
    main()
