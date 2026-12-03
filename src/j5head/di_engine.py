"""Decision Index engine: the frozen RWKV backbone, with or without a trained output block.

Runs on an evaluation VM where the DI suite has been rebuilt from its official sources (the suite is never
uploaded from the laptop)::

    PYTHONPATH=src:di/kit python scripts/di_run_shard.py --engine j5head.di_engine:J5Engine \\
        --shard 0 --of 4 --suite-dir di/suite-0.3 --out runs/di03-j5-s0/shard-0 \\
        --option revision=<commit>                                  # S0: the untouched model
        [--option head=<run>/output_block.pt --option report=<run>/report.json]

Options (the kit passes all of them as strings)
    model, revision     backbone repo and commit (the revision is required: a release names exactly one commit)
    head, report        output block and the report written next to it (temperatures, shrink, fallback buckets);
                        without `head` the model reads out its own option-code tokens
    layout, cue, opt_rule   only without a head (a head carries the rendering it was trained on)
    orders              "given" (default) or a comma list of given,reverse,canonical: probabilities are averaged
                        over these option orders (each extra order is one more fork of the same material state)
    large               two_round (default): more than 255 options are answered in two rounds;
                        unsupported: such a question is declared as a limit instead
    over_limit          answer (default): a request longer than the trained context is still answered (in the
                        shortest layout) and counted; unsupported: it is declared as a limit instead
    fewshot             file of worked examples per question bucket (scripts/j5/head/make_fewshot.py): read once,
                        every request continues from that state; stock readout only
    prior               file of a per-position bias per (type | option count) (scripts/j5/head/make_prior.py),
                        subtracted from the option-code logits; stock readout only
    tiny_ref_dir        CPU smoke test with a tiny random model

The request text is produced by the same functions as the v4 API (`macjev.serve.schema.parse_question`,
`macjev.render.render_options`), so option texts look exactly like the ones in the head corpus.
"""
from __future__ import annotations
import hashlib
from pathlib import Path

import torch
from decision_index.engines import Engine, Unsupported

from macjev.render import render_options, serialize_state
from macjev.serve import schema
from macjev.serve.schema import ApiError, QuestionSpec, parse_question

from .layout import CTX_LIMIT
from .loading import DEFAULT_MODEL, load_backbone, resolve_revision
from .predict import ORDERS, Predictor


def _flag(v, default=None):
    if v is None:
        return default
    if isinstance(v, str) and v.lower() in ("none", "null", ""):
        return default
    return v


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def renormalise(p) -> list[float]:
    s = float(sum(p))
    return [float(x) / s for x in p] if s > 0 else [1.0 / len(p)] * len(p)


def confidence(p) -> float:
    k = len(p)
    return 1.0 if k <= 1 else float(min(1.0, max(0.0, (k * max(p) - 1) / (k - 1))))


def parse_any(qid: str, q, allow_large: bool) -> QuestionSpec:
    """`parse_question`, except that a choice question with more options than the API limit is accepted when
    `allow_large` (it is then answered in two rounds). Every other validation error is raised unchanged."""
    try:
        return parse_question(qid, q)
    except ApiError as e:
        crit = q.get("criteria") if isinstance(q, dict) else None
        large = isinstance(q, dict) and q.get("type") == "choice" and isinstance(crit, dict) and len(crit) > schema.MAX_CHOICE_OPTIONS
        if not large:
            raise
        if not allow_large:
            raise Unsupported(f"declared limit: {e.message}") from None
        ins = schema._instructions(q.get("instructions"), qid)
        out = {}
        for name, desc in crit.items():
            if not name.strip():
                raise
            out[name] = schema._description(desc, qid, f"criteria[{name!r}]")
        return QuestionSpec(qid, "choice", {"t": "choice", "ins": ins, "crit": out}, list(out))


def answer(q: QuestionSpec, probs: list[float]) -> dict:
    """One probability per rendered option (the order of `render_options`) -> the systemone answer object."""
    pr = renormalise(probs)
    if q.type == "noul":
        return {"type": "noul", "noul": float(pr[1])}                 # rendered as [false, true]
    if q.type == "choice":
        i = max(range(len(pr)), key=pr.__getitem__)
        return {"type": "choice", "choice": q.options[i], "probabilities": dict(zip(q.options, pr)), "confidence": confidence(pr)}
    return {"type": "score", "score": float(sum(k * v for k, v in enumerate(pr))), "legend": dict(q.legend),
            "probabilities": dict(zip(q.options, pr)), "confidence": confidence(pr)}


class J5Engine(Engine):
    name = "j5-rwkv7-g1l-7.2b"
    latency = ("In-process request wall time: systemone request -> one text rendering (material read once, in batch "
               "size 1) -> one fork of the recurrent state per question and option order -> option-code logits "
               "(+ output block) -> per-type temperature; excludes model loading.")

    def __init__(self, model=DEFAULT_MODEL, revision=None, head=None, report=None, layout=None, cue=None, orders="given",
                 device="cuda", large="two_round", over_limit="answer", max_ans_tokens="16000", tiny_ref_dir=None,
                 opt_rule=None, fewshot=None, prior=None, **options):
        super().__init__(model=model, revision=revision, head=head, report=report, layout=layout, cue=cue, orders=orders,
                         device=device, large=large, over_limit=over_limit, max_ans_tokens=max_ans_tokens,
                         tiny_ref_dir=tiny_ref_dir, opt_rule=opt_rule, fewshot=fewshot, prior=prior, **options)
        head, report, tiny = _flag(head), _flag(report), _flag(tiny_ref_dir)
        fewshot, prior = _flag(fewshot), _flag(prior)
        self.orders = tuple(o for o in str(orders).split(",") if o)
        if not self.orders or any(o not in ORDERS for o in self.orders):
            raise ValueError(f"orders takes a comma list of {', '.join(ORDERS)}")
        if large not in ("two_round", "unsupported") or over_limit not in ("answer", "unsupported"):
            raise ValueError("large = two_round | unsupported; over_limit = answer | unsupported")
        self.large, self.over_limit = large, over_limit
        if head and not report:
            raise ValueError("a head needs the report written next to it (temperatures, shrink, fallback buckets)")
        rev = "tiny-random" if tiny else resolve_revision(model, _flag(revision))
        net, encode = load_backbone(model, None if tiny else rev, device, tiny)
        self.pred = Predictor(net, encode, head=head, report=report, layout=_flag(layout), cue=_flag(cue), orders=self.orders,
                              max_tokens=CTX_LIMIT, max_ans_tokens=int(max_ans_tokens), opt_rule=_flag(opt_rule),
                              fewshot=fewshot, prior=prior)
        self.device = next(net.parameters()).device
        self.stats = {"requests": 0, "over_limit": 0, "shorter_layout": 0, "two_round_questions": 0}
        self.provenance = {
            "backbone": model, "backbone_revision": rev, "backbone_trained": False,
            "output_block": None if not head else {"file": Path(head).name, "sha256": _sha256(head), "mode": self.pred.head.mode,
                                                   "trained_parameters": self.pred.head.n_trainable()},
            "report_sha256": _sha256(report) if report else None,
            "layout": self.pred.layout, "cue": self.pred.cue, "opt_rule": self.pred.opt_rule, "orders": list(self.orders),
            "temperature": self.pred.temps, "shrink": self.pred.shrink, "stock_buckets": sorted(self.pred.stock_buckets),
            "context_limit": CTX_LIMIT, "max_single_round_options": self.pred.max_options, "large": large, "over_limit": over_limit,
            "fewshot": None if not fewshot else {"sha256": _sha256(fewshot), "prefix_tokens": {k: n for k, (_, n) in self.pred.prefix.items()}},
            "prior": None if not prior else {"sha256": _sha256(prior), "buckets": len(self.pred.prior)},
        }

    def runtime(self):
        p = next(self.pred.bb.model.parameters())
        return {"runtime": {"torch": torch.__version__, "device": str(self.device), "dtype": str(p.dtype).replace("torch.", ""),
                            "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
                            "counters": dict(self.stats)}}

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def close(self):
        self.pred = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __call__(self, state, questions, images=(), prompt=None, **inputs):
        if images:
            raise Unsupported("declared limit: text only")
        specs = [parse_any(qid, q, self.large == "two_round") for qid, q in questions.items()]
        req = {"state": serialize_state(state),
               "questions": [{"ins": s.internal["ins"], "options": render_options(s.internal), "qtype": s.type} for s in specs]}
        probs = self.pred([req])[0]
        info = self.pred.last_info[0]
        self.stats["requests"] += 1
        self.stats["over_limit"] += int(info["over_limit"])
        self.stats["shorter_layout"] += int(info["layout"] != (info.get("wanted") or self.pred.layout))
        self.stats["two_round_questions"] += len(info["two_round"])
        if info["over_limit"] and self.over_limit == "unsupported":
            raise Unsupported(f"declared limit: the request is longer than the trained context of {CTX_LIMIT:,} tokens")
        response = {"model": self.name, "answers": {s.id: answer(s, p) for s, p in zip(specs, probs)},
                    "usage": {"input_tokens": int(info["n_tokens"]), "output_tokens": 0}}
        return response, {"layout": info["layout"], "over_limit": info["over_limit"], "two_round": info["two_round"]}
