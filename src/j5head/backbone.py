"""Frozen RWKV-7 backbone: read a batch of requests once, fork the state per question, collect features.

Works with the official Transformers-format model (`Rwkv7ForCausalLM`, loaded with trust_remote_code=True).
Nothing here has trainable parameters; every call runs under torch.no_grad().

Per question it can return
  code_logits  [n_codes]            stock LM-head logits of the option-code tokens at the final position
                                    (the zero-training baseline, and the starting point of the output block)
  final        [n_taps, hidden]     tapped hidden states at the final position
  opts         [n_opt, n_taps, hidden]   tapped hidden states at the end of each displayed option line
  block        [T, n_taps, hidden]  tapped hidden states over the whole answer block (for sequence tails)

Tap t (0..num_layers) is the residual stream entering block t; tap num_layers is the output of `ln_out`
(the same numbering as `output_hidden_states`). Taps are captured by forward hooks at the few positions that are
needed, so the 33 full-length layer outputs are never kept (270 KB per padded token on the 7.2B model).
The option-code logits are computed in fp32 from the top-layer vector: a bf16 logit near 10 is rounded to steps
of 0.06, a logit near 20 to steps of 0.125, which is more than the differences the block is trained on.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass

import torch

from .layout import RenderedRequest


@dataclass
class QuestionFeatures:
    req: int                 # index of the request in the batch
    q: int                   # index of the question inside the request
    n_opt: int
    code_logits: torch.Tensor | None = None
    marker_mass: float | None = None      # share of next-token probability that sits on the displayed option codes
    final: torch.Tensor | None = None
    opts: torch.Tensor | None = None
    block: torch.Tensor | None = None


def stack_features(feats: list[QuestionFeatures], fi: list[int], oi: list[int], use_opts: bool, device):
    """Features of a batch of questions as padded tensors: z0 [B,K], final [B,Tf,C] or None, mask [B,K],
    opts [B,K,To,C] or None. `fi` / `oi` pick the final-position and the option-end taps out of the backbone's taps."""
    B, K = len(feats), max(f.n_opt for f in feats)
    z0 = torch.full((B, K), -1e4, device=device); mask = torch.zeros((B, K), dtype=torch.bool, device=device)
    final = None if feats[0].final is None else torch.stack([f.final[fi] for f in feats]).to(device)
    opts = torch.zeros((B, K, len(oi), feats[0].opts.shape[-1]), dtype=feats[0].opts.dtype, device=device) if use_opts else None
    for b, f in enumerate(feats):
        z0[b, :f.n_opt] = f.code_logits[:f.n_opt]; mask[b, :f.n_opt] = True
        if use_opts:
            opts[b, :f.n_opt] = f.opts[:, oi]
    return z0, final, mask, opts


ANSWER_SPREAD = 1.5      # answer blocks of one batch are read in groups of similar length (see length_groups)


def length_groups(lengths: list[int], max_tokens: int | None, max_seqs: int | None = None,
                  spread: float | None = None, slack: int = 32) -> list[list[int]]:
    """Indices grouped so that (group size x its longest sequence) stays within `max_tokens` padded tokens and the
    group has at most `max_seqs` sequences (every sequence carries its own recurrent state).
    Sorted by length first, so a group pads little. One over-long sequence still forms a group of its own.
    `spread`: a group is also closed when the newcomer is longer than spread x the group's shortest + `slack`
    tokens. Without it one long sequence pads every short one of its group up to its own length (answer blocks of
    one batch run from 20 to thousands of tokens: measured 3.0x padding on the S0 probe set, 1.2x with 1.5)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    if not max_tokens and not max_seqs and not spread:
        return [order]
    groups, cur = [], []
    for i in order:                                       # ascending: the newcomer is the longest of its group
        if cur and ((max_tokens and (len(cur) + 1) * lengths[i] > max_tokens) or (max_seqs and len(cur) >= max_seqs)
                    or (spread and lengths[i] > spread * lengths[cur[0]] + slack)):
            groups.append(cur); cur = []
        cur.append(i)
    return groups + ([cur] if cur else [])


def fork_state(state, indices: torch.Tensor):
    """The recurrent state of the given batch rows (rows may repeat) as a NEW state object; `state` is not touched.

    Only the per-layer containers are copied, never the tensors: selecting rows builds new tensors, and the backbone
    then writes into those. (The model updates a state IN PLACE, so reading two groups of answer blocks from one
    shared state object would let the first group corrupt the second.)"""
    try:
        new = copy.copy(state)
        new.layers = [copy.copy(layer) for layer in state.layers]
        for layer in new.layers:
            for k, v in list(vars(layer).items()):
                if isinstance(v, (list, dict)):
                    setattr(layer, k, copy.copy(v))
    except (AttributeError, TypeError):                   # an unknown state class: pay for a full copy
        new = copy.deepcopy(state)
    new.batch_select_indices(indices)
    return new


def _pad(seqs: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor]:
    T = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, :len(s)] = 1
    return ids, mask


class FrozenBackbone:
    def __init__(self, model, taps: list[int], code_token_ids: list[int], use_hooks: bool = True):
        """`taps`: 0..num_layers (num_layers = after ln_out). `use_hooks=False` falls back to output_hidden_states."""
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.core = getattr(model, "rwkv7", model)
        self.lm_head = getattr(model, "head", None)
        self.taps = list(taps)
        self.n_layers = model.config.num_hidden_layers
        if any(t < 0 or t > self.n_layers for t in self.taps):
            raise ValueError(f"taps {self.taps} outside 0..{self.n_layers}")
        self.code_ids = torch.tensor(code_token_ids, dtype=torch.long)
        blocks = getattr(self.core, "blocks", None)
        self.blocks = blocks if use_hooks and blocks is not None and len(blocks) == self.n_layers else None
        self._head32 = None

    @property
    def device(self):
        return next(self.model.parameters()).device

    def head32(self):
        """fp32 copy of the LM head, made once (1.07 GB on the 7.2B model)."""
        if self._head32 is None:
            b = self.lm_head.bias
            self._head32 = (self.lm_head.weight.detach().float(), None if b is None else b.detach().float())
        return self._head32

    def readout(self, h: torch.Tensor, n_opt: list[int] | None = None, chunk: int = 512):
        """Top-layer vectors [N, C] -> option-code logits [N, n_codes] in fp32 (+ marker mass [N] when n_opt is given)."""
        w, b = self.head32()
        ids = self.code_ids.to(h.device)
        codes, mass = [], []
        for s in range(0, len(h), chunk):
            full = h[s:s + chunk].float() @ w.T
            if b is not None:
                full = full + b
            c = full[:, ids]
            codes.append(c)
            if n_opt is not None:
                k = torch.tensor(n_opt[s:s + chunk], device=h.device).unsqueeze(1)
                shown = c.masked_fill(torch.arange(c.shape[1], device=h.device).unsqueeze(0) >= k, float("-inf"))
                mass.append(torch.exp(torch.logsumexp(shown, -1) - torch.logsumexp(full, -1)))
        return torch.cat(codes), (torch.cat(mass) if mass else None)

    def _pass(self, ids, mask, state, rows, pos, need_taps: bool, full: bool = False):
        """One backbone pass. Returns (out, got) with got[t] = tap t at (rows[i], pos[i]), [M, C];
        `full` returns whole sequences instead: got[t] = [N, T, C]."""
        got, handles = {}, []
        hooked = need_taps and self.blocks is not None and not full
        if hooked:
            for t in self.taps:
                if t < self.n_layers:
                    def grab(_mod, args, kwargs, t=t):
                        x = args[0] if args else next(iter(kwargs.values()))
                        got[t] = x[rows, pos]
                    handles.append(self.blocks[t].register_forward_pre_hook(grab, with_kwargs=True))
        try:
            out = self.core(input_ids=ids, attention_mask=mask, state=state, use_cache=True,
                            output_hidden_states=need_taps and not hooked)
        finally:
            for h in handles:
                h.remove()
        if need_taps and not hooked:
            got = {t: out.hidden_states[t] if full else out.hidden_states[t][rows, pos] for t in self.taps}
        elif hooked and self.n_layers in self.taps:
            got[self.n_layers] = out.last_hidden_state[rows, pos]
        return out, got

    @torch.no_grad()
    def prefix_state(self, ids: list[int]):
        """The recurrent state after a fixed token prefix, read once as a single sequence. `read(..., prefix=state)`
        starts every preamble of the batch from a copy of it (the prefix costs nothing per request)."""
        t = torch.tensor([ids], dtype=torch.long, device=self.device)
        return self.core(input_ids=t, attention_mask=torch.ones_like(t), use_cache=True).state

    @torch.no_grad()
    def read(self, batch: list[RenderedRequest], want: tuple[str, ...] = ("code_logits", "final"),
             to_cpu: bool = True, max_ans_tokens: int | None = None, max_seqs: int | None = None,
             prefix=None) -> list[QuestionFeatures]:
        """`to_cpu=False` keeps the features on the model's device (online training: no round trip through RAM).
        `max_ans_tokens` / `max_seqs`: the answer blocks are read in groups of at most this many padded tokens and
        sequences; each group forks the preamble states of its own rows (a state is 34 MB per sequence on the
        7.2B model)."""
        dev = self.device
        mv = (lambda x: x.cpu()) if to_cpu else (lambda x: x)
        # 1. preambles, read once
        ids, mask = _pad([r.preamble for r in batch], dev)
        if prefix is None:
            out = self.core(input_ids=ids, attention_mask=mask, use_cache=True)
        else:                                               # every request continues the same prefix
            start = fork_state(prefix, torch.zeros(len(batch), dtype=torch.long, device=dev))
            out = self.core(input_ids=ids, attention_mask=mask, state=start, use_cache=True)
        state = out.state
        del out
        # 2. answer blocks: every question of every request is one fork of its request's state
        owner = [b for b, r in enumerate(batch) for _ in r.answers]
        qidx = [qi for r in batch for qi in range(len(r.answers))]
        answers = [a for r in batch for a in r.answers]
        need_taps = any(w in want for w in ("final", "opts", "block"))
        full = "block" in want
        feats: list[QuestionFeatures | None] = [None] * len(answers)
        for g in length_groups([len(a.ids) for a in answers], max_ans_tokens, max_seqs, spread=ANSWER_SPREAD):
            st = fork_state(state, torch.tensor([owner[i] for i in g], dtype=torch.long, device=dev))
            sub = [answers[i] for i in g]
            ids, mask = _pad([a.ids for a in sub], dev)
            # positions whose taps are kept: the final position of every answer, then its option ends
            rows, pos, start = [], [], []
            for n, a in enumerate(sub):
                start.append(len(rows))
                p = [a.final] + (a.opt_end if "opts" in want else [])
                rows += [n] * len(p); pos += p
            rows_t = torch.tensor(rows, dtype=torch.long, device=dev); pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
            out, got = self._pass(ids, mask, st, rows_t, pos_t, need_taps, full)
            hs = None
            if need_taps:
                hs = mv(torch.stack([got[t] for t in self.taps], dim=-2))     # [M, taps, C], or [N, T, taps, C] when full
            n_opt = [len(a.opt_end) for a in sub]
            codes = mass = None
            if "code_logits" in want:
                fin = torch.tensor([a.final for a in sub], dtype=torch.long, device=dev)
                top = out.last_hidden_state[torch.arange(len(sub), device=dev), fin]
                codes, mass = self.readout(top, n_opt)
                codes, mass = mv(codes), mass.tolist()
            del out, got, st
            for n, (i, a) in enumerate(zip(g, sub)):
                f = QuestionFeatures(req=owner[i], q=qidx[i], n_opt=n_opt[n])
                if codes is not None:
                    f.code_logits = codes[n]; f.marker_mass = float(mass[n])
                if hs is not None and full:
                    if "final" in want:
                        f.final = hs[n, a.final]
                    if "opts" in want:
                        f.opts = hs[n, a.opt_end]
                    f.block = hs[n, :len(a.ids)]
                elif hs is not None:
                    s0 = start[n]
                    if "final" in want:
                        f.final = hs[s0]
                    if "opts" in want:
                        f.opts = hs[s0 + 1:s0 + 1 + n_opt[n]]
                feats[i] = f
        return feats

    def read_safe(self, batch: list[RenderedRequest], want: tuple[str, ...] = ("code_logits", "final"),
                  to_cpu: bool = True, skip_single: bool = False, max_ans_tokens: int | None = None,
                  max_seqs: int | None = None, prefix=None) -> tuple[list[QuestionFeatures], list[int]]:
        """`read` with an out-of-memory fallback: the batch is halved until it fits.

        Returns (features, skipped request indices). A single request that still does not fit is retried with its
        answer blocks read one at a time; if that fails too it is skipped when `skip_single` (training), otherwise
        the error is raised (extraction and serving: nothing may go missing).
        """
        try:
            return self.read(batch, want, to_cpu, max_ans_tokens, max_seqs, prefix), []
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1 and max_ans_tokens == 1 and not skip_single:
                raise
        torch.cuda.empty_cache()             # outside the except block: the failed pass's tensors are released by now
        if len(batch) == 1:
            if max_ans_tokens == 1:
                return [], [0]
            return self.read_safe(batch, want, to_cpu, skip_single, max_ans_tokens=1, prefix=prefix)    # one answer block per pass
        h = len(batch) // 2
        a, sa = self.read_safe(batch[:h], want, to_cpu, skip_single, max_ans_tokens, max_seqs, prefix)
        b, sb = self.read_safe(batch[h:], want, to_cpu, skip_single, max_ans_tokens, max_seqs, prefix)
        for f in b:
            f.req += h
        return a + b, sa + [h + i for i in sb]

    @torch.no_grad()
    def read_unforked(self, flat_ids: list[int], final: int):
        """Reference path: one question as a single sequence (preamble + answer block), no fork, no padding, no hooks."""
        dev = self.device
        ids = torch.tensor([flat_ids], dtype=torch.long, device=dev)
        out = self.core(input_ids=ids, use_cache=False, output_hidden_states=True)
        hs = torch.stack([out.hidden_states[t] for t in self.taps], dim=2)       # [1, T, taps, C]
        logits, _ = self.readout(out.last_hidden_state[0, final].unsqueeze(0))
        return logits[0].cpu(), hs[0, final].cpu()
