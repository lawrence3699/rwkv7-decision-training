"""The J5 output block: the only trainable part. The RWKV-7 backbone stays frozen.

Inputs per question (all produced by the frozen backbone, see backbone.py)
    z0      [K]              stock LM-head logits of the K displayed option codes at the final position
    final   [Tf, C]          tapped hidden states at the final position
    opts    [K, To, C]       tapped hidden states at the end of each displayed option line   (optional)
    qtype   0 = choice, 1 = noul (yes/no), 2 = score (ordinal scale)
Output
    logits  [K]              one score per displayed option; softmax gives the probabilities

The block is a RESIDUAL on top of the stock readout:  logits = gamma[qtype] * z0 + delta(features).
`delta` is zero at initialisation, so before any training the model answers exactly like the untouched
RWKV model reading out its own option-code tokens. Training can only move away from that baseline.

Levels (mode), smallest first
    "probe"     delta = W . LayerNorm(x_t)             x_t = ONE tapped layer at the final position (the last of the
                                                       final taps given). A measuring tool: run it for every layer to
                                                       see where the answer is readable. `residual=False` drops z0 and
                                                       makes it a plain linear probe.
    "fold"      delta_k = dW[k] . x_top                x_top = top-layer vector (after ln_out); dW is 255 x hidden, no
                                                       bias, shared by all question types. It can be ADDED INTO the 255
                                                       option-code rows of the stock LM head (`fold_into_lm_head`):
                                                       the product is then an ordinary RWKV weight file, no extra code.
    "final"     delta = W(MLP(q))                      q = the final-position taps, combined (see tap_mix)
    "set"       delta_k = w . DeepSets(o_k | all o, q)  adds per-option vectors; no attention anywhere
    "set_attn"  same with a small self-attention over the option set (comparison arm; not attention-free)

tap_mix: how several tapped layers become one vector
    "mix"   softmax-weighted average of the normalised layers, then one projection (layers share directions)
    "cat"   every layer has its own normalisation and projection; the results are concatenated and merged
code_emb (set levels): add a learned vector per display slot (A, B, C, ...). Off by default: with it the head can
    learn "slot A is right more often", which is a property of a dataset, not of the question.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

QTYPES = {"choice": 0, "noul": 1, "score": 2}
MODES = ("probe", "fold", "final", "set", "set_attn")
SET_MODES = ("set", "set_attn")
NEG = -1e4


class TapMix(nn.Module):
    """Softmax-weighted mix of tapped layers, each normalised first, then projected: [..., n_taps, C] -> [..., d]."""

    def __init__(self, n_taps: int, hidden: int, d: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_taps)])
        self.alpha = nn.Parameter(torch.zeros(n_taps))
        self.proj = nn.Linear(hidden, d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.alpha, dim=0)
        return self.proj(sum(w[t] * self.norms[t](h[..., t, :]) for t in range(len(self.norms))))


class TapCat(nn.Module):
    """Each tapped layer gets its own normalisation and projection; concatenated, then merged: [..., n_taps, C] -> [..., d]."""

    def __init__(self, n_taps: int, hidden: int, d: int):
        super().__init__()
        dt = max(64, d // 2)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_taps)])
        self.proj = nn.ModuleList([nn.Linear(hidden, dt) for _ in range(n_taps)])
        self.merge = nn.Linear(n_taps * dt, d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        parts = [F.gelu(self.proj[t](self.norms[t](h[..., t, :]))) for t in range(len(self.norms))]
        return self.merge(torch.cat(parts, dim=-1))


class _MLP(nn.Module):
    def __init__(self, d_in: int, d: int, d_out: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d_out))

    def forward(self, x):
        return self.net(x)


class DeepSetLayer(nn.Module):
    """Permutation-equivariant, attention-free: every option sees the mean and max of all options and q."""

    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(4 * d)
        self.mlp = _MLP(4 * d, 2 * d, d, dropout)

    def forward(self, o, q, mask):                       # o [B,K,d], q [B,d], mask [B,K] bool
        m = mask.unsqueeze(-1)
        mean = (o * m).sum(1) / m.sum(1).clamp(min=1)
        mx = o.masked_fill(~m, NEG).max(1).values
        ctx = torch.cat([mean, mx, q], dim=-1).unsqueeze(1).expand(-1, o.shape[1], -1)
        return o + self.mlp(self.norm(torch.cat([o, ctx], dim=-1)))


class AttnSetLayer(nn.Module):
    def __init__(self, d: int, dropout: float, heads: int = 8):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                                batch_first=True, norm_first=True)

    def forward(self, o, q, mask):
        x = torch.cat([q.unsqueeze(1), o], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        return self.layer(x, src_key_padding_mask=pad)[:, 1:]


class OutputBlock(nn.Module):
    def __init__(self, hidden: int = 4096, n_taps_final: int = 4, n_taps_opt: int = 1, d: int = 1024,
                 n_codes: int = 255, mode: str = "set", depth: int = 2, dropout: float = 0.1,
                 tap_mix: str = "mix", code_emb: bool = False, residual: bool = True):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        if tap_mix not in ("mix", "cat"):
            raise ValueError(tap_mix)
        if mode == "fold" and not residual:
            raise ValueError("the fold level is a correction of the stock readout: it cannot drop z0")
        self.cfg = dict(hidden=hidden, n_taps_final=n_taps_final, n_taps_opt=n_taps_opt, d=d, n_codes=n_codes,
                        mode=mode, depth=depth, dropout=dropout, tap_mix=tap_mix, code_emb=code_emb, residual=residual)
        self.mode, self.n_codes, self.residual = mode, n_codes, residual
        if mode == "fold":                                # the LAST final tap must be the top layer (after ln_out)
            self.dW = nn.Parameter(torch.zeros(n_codes, hidden))
            return
        if mode == "probe":
            self.norm = nn.LayerNorm(hidden)
            self.out = nn.Linear(hidden, n_codes)
        else:
            taps = TapMix if tap_mix == "mix" else TapCat
            self.tap_f = taps(n_taps_final, hidden, d)
            self.qtype_emb = nn.Embedding(len(QTYPES), d)
            self.q_mlp = _MLP(d, 2 * d, d, dropout)
            self.q_norm = nn.LayerNorm(d)
            self.gamma = nn.Parameter(torch.ones(len(QTYPES)))
            if mode == "final":
                self.out = nn.Linear(d, n_codes)
            else:
                self.tap_o = taps(n_taps_opt, hidden, d)
                self.code_emb = nn.Embedding(n_codes, d) if code_emb else None
                layer = DeepSetLayer if mode == "set" else AttnSetLayer
                self.layers = nn.ModuleList([layer(d, dropout) for _ in range(depth)])
                self.o_norm = nn.LayerNorm(d)
                self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)     # delta == 0 at step 0

    def config(self) -> dict:
        """Constructor arguments: stored in every checkpoint, so a head is rebuilt without guessing."""
        return dict(self.cfg)

    def forward(self, z0, final, qtype, mask, opts=None):
        """z0 [B,K], final [B,Tf,C], qtype [B] long, mask [B,K] bool, opts [B,K,To,C] or None -> logits [B,K]."""
        K = z0.shape[1]
        if self.mode == "fold":
            delta = final[:, -1].float() @ self.dW[:K].T
            return (z0.float() + delta).masked_fill(~mask, NEG)
        if self.mode == "probe":
            delta = self.out(self.norm(final[:, -1].float()))[:, :K]
            return (z0.float() + delta if self.residual else delta).masked_fill(~mask, NEG)
        q = self.tap_f(final.float()) + self.qtype_emb(qtype)
        q = self.q_norm(q + self.q_mlp(q))
        if self.mode == "final":
            delta = self.out(q)[:, :K]
        else:
            o = self.tap_o(opts.float())
            if self.code_emb is not None:
                o = o + self.code_emb.weight[:K].unsqueeze(0)
            for layer in self.layers:
                o = layer(o, q, mask)
            delta = self.out(self.o_norm(o)).squeeze(-1)
        logits = self.gamma[qtype].unsqueeze(1) * z0.float() + delta if self.residual else delta
        return logits.masked_fill(~mask, NEG)

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


@torch.no_grad()
def folded_rows(block: "OutputBlock", lm_head_weight: torch.Tensor, code_token_ids: list[int],
                scale: float = 1.0, temperature: float = 1.0) -> torch.Tensor:
    """The 255 option-code rows of the LM head with the trained correction added, in fp32: [n_codes, hidden].
    `scale` is the shrink factor chosen on held-out data (1 = the full correction, 0 = the stock rows);
    `temperature` divides the rows (one global temperature is the only calibration a weight matrix can carry)."""
    if block.mode != "fold":
        raise ValueError("only the 'fold' level can be merged into the LM head")
    idx = torch.tensor(code_token_ids, dtype=torch.long, device=lm_head_weight.device)
    rows = lm_head_weight.detach()[idx].float() + scale * block.dW.detach().to(lm_head_weight.device).float()
    return rows / temperature


@torch.no_grad()
def fold_into_lm_head(block: "OutputBlock", lm_head_weight: torch.Tensor, code_token_ids: list[int],
                      scale: float = 1.0, temperature: float = 1.0) -> torch.Tensor:
    """A copy of the stock LM-head matrix whose option-code rows carry the correction. The sum is formed in fp32
    and then cast to the matrix's own precision; every other row is returned bit-for-bit unchanged."""
    w = lm_head_weight.detach().clone()
    idx = torch.tensor(code_token_ids, dtype=torch.long, device=w.device)
    w[idx] = folded_rows(block, lm_head_weight, code_token_ids, scale, temperature).to(w.dtype)
    return w


def targets_from(gold: list[list[int]], soft: list[list[float] | None], perm: list[list[int]], K: int,
                 smoothing: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """Targets in DISPLAY order. Returns (hard [B,K], soft [B,K] with rows of zeros where there is no teacher)."""
    B = len(gold)
    hard, sft = torch.zeros(B, K), torch.zeros(B, K)
    for b in range(B):
        n = len(perm[b])
        inv = {src: p for p, src in enumerate(perm[b])}
        for g in gold[b]:
            hard[b, inv[g]] = 1.0 / len(gold[b])
        if gold[b] and smoothing:
            hard[b, :n] = hard[b, :n] * (1 - smoothing) + smoothing / n
        if soft[b] is not None:
            for src, p in enumerate(soft[b]):
                sft[b, inv[src]] = p
            sft[b] /= sft[b].sum().clamp(min=1e-9)
    return hard, sft


def output_block_loss(logits, hard, soft, qtype, weight, kl_weight: float = 0.7, ordinal_weight: float = 0.2):
    """Cross-entropy to the gold label, KL to the teacher distribution where one exists, ordinal term for scores.

    Rows with a teacher: kl_weight * CE(soft) + (1 - kl_weight) * CE(hard) (hard part skipped if there is no gold).
    Rows without: CE(hard).
    """
    logp = F.log_softmax(logits, dim=-1)
    has_soft = soft.sum(-1) > 0
    has_hard = hard.sum(-1) > 0
    ce_hard = -(hard * logp).sum(-1)
    ce_soft = -(soft * logp).sum(-1)
    w_soft = torch.where(has_soft, torch.full_like(ce_soft, kl_weight), torch.zeros_like(ce_soft))
    w_hard = torch.where(has_hard, 1 - w_soft, torch.zeros_like(ce_hard))
    w_soft = torch.where(has_hard, w_soft, has_soft.float())
    loss = w_soft * ce_soft + w_hard * ce_hard
    is_score = qtype == QTYPES["score"]
    if ordinal_weight and is_score.any():
        target = torch.where(has_soft.unsqueeze(-1), soft, hard)
        valid = (logits > NEG / 2).float()
        cdf_p = (logp.exp() * valid).cumsum(-1)
        cdf_t = (target * valid).cumsum(-1)
        emd = ((cdf_p - cdf_t) ** 2 * valid).sum(-1)
        loss = loss + ordinal_weight * emd * is_score.float()
    return (loss * weight).sum() / weight.sum().clamp(min=1e-9)


def consistency_loss(logits_a, logits_b, perm_a, perm_b):
    """Same question shown with two option orders: the two distributions, mapped back to source order, should agree.
    One batched computation (the per-pair loop below made ~14 GPU calls per pair: seconds per step on a shared GPU);
    same value and gradient as `_consistency_loss_loop` up to float rounding."""
    P = len(perm_a)
    if not P:
        return logits_a.new_zeros(())
    K = max(len(p) for p in perm_a)
    ia = torch.arange(K).repeat(P, 1); ib = ia.clone(); valid = torch.zeros(P, K, dtype=torch.bool)
    for i, (pa, pb) in enumerate(zip(perm_a, perm_b)):               # CPU only; slots past a question's options map to themselves
        k = len(pa)
        ia[i, :k] = torch.as_tensor(pa); ib[i, :k] = torch.as_tensor(pb); valid[i, :k] = True
    ia, ib, valid = ia.to(logits_a.device), ib.to(logits_a.device), valid.to(logits_a.device)

    def source_order(logits, idx):
        lp = F.log_softmax(logits[:, :K].masked_fill(~valid, NEG), -1)   # padded slots: probability exactly 0, finite log
        return torch.empty_like(lp).scatter_(1, idx, lp)

    a, b = source_order(logits_a, ia), source_order(logits_b, ib)
    m = torch.logsumexp(torch.stack([a, b]), 0) - 0.6931471805599453
    return (0.5 * ((a.exp() * (a - m)).sum(-1) + (b.exp() * (b - m)).sum(-1))).mean()


def _consistency_loss_loop(logits_a, logits_b, perm_a, perm_b):
    """Reference implementation of `consistency_loss` (one question pair at a time)."""
    total, n = logits_a.new_zeros(()), 0
    for la, lb, pa, pb in zip(logits_a, logits_b, perm_a, perm_b):
        k = len(pa)
        a = torch.empty(k, device=la.device).scatter_(0, torch.tensor(pa, device=la.device), F.log_softmax(la[:k], -1))
        b = torch.empty(k, device=lb.device).scatter_(0, torch.tensor(pb, device=lb.device), F.log_softmax(lb[:k], -1))
        m = torch.logsumexp(torch.stack([a, b]), 0) - 0.6931471805599453
        total = total + 0.5 * ((a.exp() * (a - m)).sum() + (b.exp() * (b - m)).sum())
        n += 1
    return total / max(n, 1)
