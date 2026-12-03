"""Inference: material + questions -> one probability per option, in the caller's option order.

    pred = Predictor(model, encode, head="runs/head/final/output_block.pt", report="runs/head/final/report.json")
    probs = pred([{"state": "...", "questions": [{"ins": "...", "options": ["yes", "no"], "qtype": "noul"}]}])
    probs[0][0]  ->  [0.83, 0.17]

`head=None` is the untouched model reading out its own option-code tokens (the S0 baseline, and the fallback
every release keeps). The material is read once per request; every question (and every extra option order) is one
fork of that state.

The report written by the trainers carries what was chosen on held-out data and is applied here:
    temperature    {qtype: {"a", "b"}}  ->  T(n) = exp(a + b ln n)
    shrink         logits = stock + shrink * (head - stock)
    stock_buckets  (qtype | option-count) buckets that answer with the stock readout

Nothing is ever refused. A request longer than the trained context is rendered in a shorter layout (and flagged in
`last_info` if even that is too long). A question with more options than there are single-token codes (255) is
answered in two rounds, and the options that do not reach the second round keep a non-zero probability.
"""
from __future__ import annotations
import json
from pathlib import Path

import torch

from .backbone import FrozenBackbone, stack_features
from .evalkit import bucket
from .heads import OutputBlock, QTYPES, SET_MODES
from .layout import (CTX_LIMIT, DEFAULT_CUE, DEFAULT_OPTION_RULE, Question, RenderedRequest, anchor_last, canonical_order, cue_code_ids,
                     fewshot_ids, render_answer, render_preamble)
from .loading import frozen_codes
from .metrics import temperature

ORDERS = ("given", "reverse", "canonical")


def display_order(options: list[str], qtype: str, order: str) -> list[int]:
    """given = as sent; reverse = mirrored; canonical = sorted by a hash of the option text, so the answer does not
    depend on the order the caller happened to use. Ordinal scales always keep their order."""
    idx = list(range(len(options)))
    if qtype == "score" or order == "given":
        return idx
    if order == "reverse":
        return anchor_last(options, idx[::-1])
    if order == "canonical":
        return canonical_order(options)
    raise ValueError(order)


def fewshot_key(q: dict) -> str:
    """Which set of worked examples a question gets: its type, and for choices the number of options."""
    t, n = q.get("qtype", "choice"), len(q["options"])
    return t if t != "choice" else "choice|2" if n <= 2 else "choice|3-5" if n <= 5 else "choice|6+"


def load_head(path: str | Path, device) -> tuple[OutputBlock, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    head = OutputBlock(**{**ck["head"], "dropout": 0.0})
    head.load_state_dict(ck["state_dict"])
    return head.to(device).eval().requires_grad_(False), ck


class Predictor:
    def __init__(self, model, encode, head: str | Path | None = None, report: str | Path | dict | None = None,
                 layout: str | None = None, cue: str | None = None, orders: tuple[str, ...] = ("given",),
                 max_tokens: int | None = CTX_LIMIT, max_ans_tokens: int | None = 16000, opt_rule: str | None = None,
                 fewshot: str | Path | dict | None = None, prior: str | Path | dict | None = None):
        """`fewshot`: {"buckets": {fewshot_key: [demo, ...]}} (or its file): worked examples read ONCE per bucket; every
        request of that bucket continues from the stored state. `prior`: {"qtype|n_options": [bias per DISPLAY
        position]} (or its file), subtracted from the option-code logits before the softmax. Both are for the stock
        readout: an output block was trained on features read without them."""
        dev = next(model.parameters()).device
        n_layers = model.config.num_hidden_layers
        self.encode, self.orders, self.max_tokens, self.max_ans_tokens = encode, tuple(orders), max_tokens, max_ans_tokens
        self.head, ck = (None, {}) if head is None else load_head(head, dev)
        rep = report if isinstance(report, dict) else json.load(open(report)) if report else {}
        self.temps = rep.get("temperature") or {}
        self.shrink = float(rep.get("shrink", 1.0))
        self.stock_buckets = set(rep.get("stock_buckets") or ())
        # layout, cue and option rule belong to the head: it was trained on features read in exactly that rendering
        self.layout = layout or ck.get("layout") or rep.get("layout") or "qfirst"
        self.cue = cue or ck.get("cue") or rep.get("cue") or DEFAULT_CUE
        # a head saved before option rules existed was trained on the options as they arrive
        trained_rule = None if self.head is None else (ck.get("opt_rule") or "raw")
        self.opt_rule = opt_rule or trained_rule or rep.get("opt_rule") or DEFAULT_OPTION_RULE
        for name, mine, theirs in (("layout", self.layout, ck.get("layout")), ("cue", self.cue, ck.get("cue")),
                                   ("opt_rule", self.opt_rule, trained_rule)):
            if theirs and theirs != mine:
                raise ValueError(f"the head was trained with {name} = {theirs}, not {mine}")
        taps = ck.get("taps") or [n_layers]
        opt_taps = ck.get("opt_taps") or taps[-1:]
        if self.head is not None:
            if self.head.cfg["hidden"] != model.config.hidden_size:
                raise ValueError("the head was trained for a backbone of another width")
            if self.head.mode == "fold" and taps[-1] != n_layers:
                raise ValueError("a fold head reads the top layer: its last tap must be the number of layers")
        self.codes, _ = frozen_codes(encode)
        all_taps = sorted(set(taps) | set(opt_taps))
        self.fi, self.oi = [all_taps.index(t) for t in taps], [all_taps.index(t) for t in opt_taps]
        self.bb = FrozenBackbone(model, taps=all_taps, code_token_ids=cue_code_ids(encode, self.codes, self.cue))
        self.use_opts = self.head is not None and self.head.mode in SET_MODES
        self.want = ("code_logits",) if self.head is None else \
            ("code_logits", "final", "opts") if self.use_opts else ("code_logits", "final")
        self.max_options = len(self.codes)
        self.last_info: list[dict] = []
        if (fewshot or prior) and self.head is not None:
            raise ValueError("few-shot examples and a position prior are for the stock readout, not for an output block")
        load = lambda x: x if isinstance(x, dict) else json.load(open(x, encoding="utf-8"))   # noqa: E731
        self.prior = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in (load(prior) if prior else {}).items()}
        self.prefix = {}                                     # fewshot_key -> (recurrent state after the examples, tokens)
        for key, demos in (load(fewshot)["buckets"] if fewshot else {}).items():
            if demos:
                ids = fewshot_ids(demos, self.codes, encode, self.layout, self.cue, self.opt_rule)
                self.prefix[key] = (self.bb.prefix_state(ids), len(ids))

    @staticmethod
    def _question(q: dict, perm: list[int] | None = None) -> Question:
        return Question(q["ins"], q["options"], perm, ordered=q.get("qtype") == "score")

    def _orders(self, q: dict) -> list[list[int]]:
        perms = []
        for order in self.orders:
            p = display_order(q["options"], q.get("qtype", "choice"), order)
            if p not in perms:                           # e.g. an ordinal scale: every order is the same
                perms.append(p)
        return perms

    def _run(self, jobs: list[tuple[str, list[dict], list[tuple[dict, list[int]]]]]):
        """jobs: (material, questions listed in the preamble, answer blocks = (question, display order)).
        Returns, per job, (probabilities per block in SOURCE option order, info)."""
        if not self.prefix:
            return self._run_group(jobs, None)
        out, groups = [None] * len(jobs), {}                 # a batch shares one prefix: group by the first block's bucket
        for i, job in enumerate(jobs):
            key = fewshot_key(job[2][0][0])
            groups.setdefault(key if key in self.prefix else None, []).append(i)
        for key, idx in groups.items():
            for i, res in zip(idx, self._run_group([jobs[i] for i in idx], key)):
                out[i] = res
        return out

    @torch.no_grad()
    def _run_group(self, jobs, key):
        dev = self.bb.device
        prefix, n_prefix = self.prefix[key] if key is not None else (None, 0)
        room = None if self.max_tokens is None else self.max_tokens - n_prefix
        rendered = []
        for state, listed, blocks in jobs:
            answers = [render_answer(self._question(q, perm), self.codes, self.encode, self.cue, self.opt_rule)
                       for q, perm in blocks]
            want: dict = {}
            pre, used, over = render_preamble(state, [self._question(q) for q in listed], self.encode, self.layout,
                                              max(len(a.ids) for a in answers), room, self.opt_rule, header=prefix is None,
                                              info=want)
            rendered.append(RenderedRequest(preamble=pre, answers=answers, layout=used, over_limit=over, wanted=want["wanted"]))
        feats, _ = self.bb.read_safe(rendered, want=self.want, to_cpu=False, max_ans_tokens=self.max_ans_tokens, prefix=prefix)
        z0, final, mask, opts = stack_features(feats, self.fi, self.oi, self.use_opts, dev)
        qnames = [jobs[f.req][2][f.q][0].get("qtype", "choice") for f in feats]
        logits = z0
        if self.prior:
            logits = z0.clone()
            for b, f in enumerate(feats):
                bias = self.prior.get(f"{qnames[b]}|{f.n_opt}")
                if bias is not None:
                    logits[b, :f.n_opt] -= bias
        if self.head is not None:
            qtype = torch.tensor([QTYPES[n] for n in qnames], device=dev)
            logits = self.head(z0, final, qtype, mask, opts).float()
            if self.shrink != 1.0:
                logits = z0 + self.shrink * (logits - z0)
            if self.stock_buckets:
                back = torch.tensor([f"{n}|{bucket(f.n_opt)}" in self.stock_buckets for n, f in zip(qnames, feats)], device=dev)
                logits = torch.where(back.unsqueeze(1), z0, logits)
        out = [[None] * len(j[2]) for j in jobs]
        for b, f in enumerate(feats):
            t = self.temps.get(qnames[b]) or {}
            T = float(temperature(t.get("a", 0.0), t.get("b", 0.0), f.n_opt))
            p = torch.softmax(logits[b, :f.n_opt].float() / T, dim=-1).tolist()
            src = [0.0] * f.n_opt
            for pos, s in enumerate(jobs[f.req][2][f.q][1]):
                src[s] = p[pos]
            out[f.req][f.q] = src
        return [(o, {"layout": rr.layout, "wanted": rr.wanted, "over_limit": rr.over_limit, "n_tokens": rr.n_tokens_forked})
                for o, rr in zip(out, rendered)]

    def __call__(self, requests: list[dict]) -> list[list[list[float]]]:
        """One list of probabilities per question, aligned with the question's `options`.
        `last_info[i]` then says how request i was rendered: layout used, over_limit, backbone tokens, two-round questions."""
        out = [[None] * len(req["questions"]) for req in requests]
        self.last_info = [{"layout": None, "wanted": None, "over_limit": False, "n_tokens": 0, "two_round": []} for _ in requests]
        jobs, where = [], []
        for r, req in enumerate(requests):
            qs = req["questions"]
            blocks = [(i, perm) for i, q in enumerate(qs) if len(q["options"]) <= self.max_options for perm in self._orders(q)]
            if blocks:
                jobs.append((req["state"], qs, [(qs[i], perm) for i, perm in blocks])); where.append((r, [i for i, _ in blocks]))
        for (r, idx), (probs, info) in zip(where, self._run(jobs) if jobs else []):
            for i in sorted(set(idx)):
                rows = [p for j, p in zip(idx, probs) if j == i]
                out[r][i] = [sum(col) / len(rows) for col in zip(*rows)]
            self._note(self.last_info[r], info)
        for r, req in enumerate(requests):
            for i, q in enumerate(req["questions"]):
                if out[r][i] is None:
                    out[r][i] = self._two_rounds(req["state"], q, self.last_info[r])
        return out

    @staticmethod
    def _note(info: dict, new: dict):
        info["layout"] = info["layout"] or new["layout"]
        info["wanted"] = info.get("wanted") or new.get("wanted")
        info["over_limit"] = info["over_limit"] or new["over_limit"]
        info["n_tokens"] += new["n_tokens"]

    def _two_rounds(self, state: str, q: dict, info: dict) -> list[float]:
        """More options than single-token codes. Round 1 scores equal chunks of the option list (all chunks are
        forks of one reading of the material); round 2 scores the best of every chunk together. An option that
        misses round 2 keeps its round-1 odds against the finalists of its own chunk, so nothing is set to zero."""
        n, m = len(q["options"]), self.max_options
        k = -(-n // m)
        if k > m:
            raise ValueError(f"{n} options: more than {m * m} cannot be ranked in two rounds")
        size = -(-n // k)
        chunks = [list(range(s, min(s + size, n))) for s in range(0, n, size)]
        per = max(1, m // len(chunks))
        sub = [{**q, "options": [q["options"][i] for i in c]} for c in chunks]
        p1, i1 = self._run([(state, [q], [(s, self._orders(s)[0]) for s in sub])])[0]
        fin = sorted(c[j] for c, p in zip(chunks, p1) for j in sorted(range(len(c)), key=lambda j: -p[j])[:per])
        q2 = {**q, "options": [q["options"][i] for i in fin]}
        p2, i2 = self._run([(state, [q], [(q2, self._orders(q2)[0])])])[0]
        won = dict(zip(fin, p2[0]))
        score = [0.0] * n
        for c, p in zip(chunks, p1):
            inside = [j for j in range(len(c)) if c[j] in won]
            scale = sum(won[c[j]] for j in inside) / max(sum(p[j] for j in inside), 1e-12)
            for j, i in enumerate(c):
                score[i] = max(won[i] if i in won else scale * p[j], 1e-12)
        self._note(info, i1); self._note(info, i2)
        info["two_round"].append({"options": n, "chunks": len(chunks), "finalists": len(fin)})
        tot = sum(score)
        return [s / tot for s in score]
