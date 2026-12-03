"""Loss of the full fine-tune, on the option-code logits of a batch of answer blocks.

    restricted   softmax over the SHOWN codes only: 0.7 x cross-entropy to the teacher distribution + 0.3 x to the
                 gold label where a teacher exists, else to the gold label with label smoothing
                 (j5head.heads.output_block_loss; score questions add an ordinal term there)
    vocab        cross-entropy over the WHOLE vocabulary: the model should write the code itself, not merely prefer
                 it among the codes (keeps the probability mass on the shown codes, so a trained checkpoint still
                 answers when it is used as a plain text-continuation model). Its target is
                   plain   the unsmoothed gold label (the teacher's distribution only where there is no gold): the
                           first runs (weight 0.1). It pulls every question towards a one-hot answer over the whole
                           vocabulary, against the teacher's distribution that the restricted term asks for
                   mixed   the target of the restricted term itself: 0.7 x teacher + 0.3 x smoothed gold where a
                           teacher exists, else the smoothed gold (the v4 runs, weight 0.02; 2026-11-29)
    consistency  the same question in two option orders should get the same distribution
                 (j5head.heads.consistency_loss)
"""
from __future__ import annotations

import torch

from j5head.heads import NEG, QTYPES, consistency_loss, output_block_loss, targets_from


def ft_loss(codes: torch.Tensor, logz: torch.Tensor, metas: list[dict], pairs: list[tuple[int, int]],
            kl_weight: float = 0.7, smoothing: float = 0.05, ordinal_weight: float = 0.2,
            consistency_weight: float = 0.1, vocab_weight: float = 0.1, vocab_target: str = "plain"):
    """codes [N, n_codes] and logz [N] from TrainableRwkv.forward_batch; metas[i] = {gold, soft, perm, qtype,
    weight} of row i in DISPLAY terms (perm = the order shown); pairs = rows that show the same question in two
    orders. Returns (mean loss over the batch's question weight, that weight, the parts as floats)."""
    dev = codes.device
    n_opt = torch.tensor([len(m["perm"]) for m in metas], device=dev)
    K = int(n_opt.max())
    mask = torch.arange(K, device=dev).unsqueeze(0) < n_opt.unsqueeze(1)
    logits = codes[:, :K].float().masked_fill(~mask, NEG)
    hard, soft = targets_from([m["gold"] for m in metas], [m["soft"] for m in metas], [m["perm"] for m in metas], K, smoothing)
    plain, _ = targets_from([m["gold"] for m in metas], [None] * len(metas), [m["perm"] for m in metas], K, 0.0)
    hard, soft, plain = hard.to(dev), soft.to(dev), plain.to(dev)
    qtype = torch.tensor([QTYPES[m["qtype"]] for m in metas], device=dev)
    weight = torch.tensor([float(m["weight"]) for m in metas], device=dev)
    wsum = weight.sum().clamp(min=1e-9)

    restricted = output_block_loss(logits, hard, soft, qtype, weight, kl_weight, ordinal_weight)
    loss, parts = restricted, {"restricted": float(restricted.detach())}
    if vocab_weight:
        if vocab_target == "plain":
            target = torch.where(plain.sum(-1, keepdim=True) > 0, plain, soft)    # no gold: the teacher's distribution
        elif vocab_target == "mixed":                                             # the weights of output_block_loss
            has_soft, has_hard = soft.sum(-1, keepdim=True) > 0, hard.sum(-1, keepdim=True) > 0
            w_soft = torch.where(has_soft, torch.where(has_hard, kl_weight, 1.0), 0.0)
            target = w_soft * soft + torch.where(has_hard, 1.0 - w_soft, 0.0) * hard
        else:
            raise ValueError("vocab_target: plain | mixed")
        logp_full = (codes[:, :K].float() - logz.float().unsqueeze(1)).masked_fill(~mask, 0.0)
        vocab = ((-(target * logp_full).sum(-1)) * weight).sum() / wsum
        loss = loss + vocab_weight * vocab; parts["vocab"] = float(vocab.detach())
    if pairs and consistency_weight:
        ia, ib = [a for a, _ in pairs], [b for _, b in pairs]
        cons = consistency_loss(logits[ia], logits[ib], [metas[i]["perm"] for i in ia], [metas[i]["perm"] for i in ib])
        loss = loss + consistency_weight * cons; parts["consistency"] = float(cons.detach())
    with torch.no_grad():
        shown = logits.masked_fill(~mask, float("-inf"))
        parts["mass"] = float(torch.exp(torch.logsumexp(shown, -1) - logz.float()).mean())
        has = plain.sum(-1) > 0
        top = logits.argmax(-1)
        parts["acc"] = float((plain[torch.arange(len(metas), device=dev), top] > 0)[has].float().mean()) if has.any() else float("nan")
    return loss, float(wsum), parts
