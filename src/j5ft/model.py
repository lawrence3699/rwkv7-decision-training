"""Trainable RWKV-7 (full fine-tuning): every weight is trained, the answer is read from the model's own LM head.

Works with the official Transformers-format model (`Rwkv7ForCausalLM`). Three things differ from the frozen path
(j5head.backbone.FrozenBackbone); scripts/j5/ft/test_ft_tiny.py checks each of them against the official forward:

  blocks one by one   The model's own forward hands its blocks a cache object, and with gradient checkpointing on it
                      refuses to carry a state at all (a replayed block would re-read a state the first pass already
                      advanced). Here every block is called through `Rwkv7Block.forward` itself with a throw-away
                      holder for its three state tensors, so the state goes in and comes out as plain tensors.
                      Checkpointing and a forked state then work together, and the gradient of an answer block flows
                      back through the state into the material and the question list.
  precision           Master weights are fp32 (an update at lr 1.5e-5 is far below one bf16 step of a weight);
                      matrix products run in bf16 under autocast. The WKV recurrence is taken OUT of autocast: the
                      chunked form divides by a running decay product and is written for fp32, autocast would run
                      its einsums in bf16 without saying so.
  readout             Full-vocabulary logits in fp32 at the cue position of every answer block, never for a whole
                      sequence. The option-code columns are the answer; the full row gives the share of probability
                      that sits on the shown codes.

A request is read as in serving: the preamble (question list + material) once, then one fork of the recurrent state
per answer block (`fork=True`). `fork=False` reads every question as its own full sequence: the reference the fork
is tested against, and the fallback if the fork cannot be used on the real model.
"""
from __future__ import annotations
import sys

import torch
from torch.utils.checkpoint import checkpoint

from j5head.backbone import ANSWER_SPREAD, QuestionFeatures, _pad, length_groups
from j5head.layout import RenderedRequest

MODEL_29B = "RWKV/RWKV7-G1l-2.9B-20261031"
REV_29B = "80a22af822eb49b5c5a370abccf7a4a365f0f863"


def install_fp32_wkv(model) -> bool:
    """Replace the model's `chunked` WKV entry by the same function with autocast switched off inside it.

    The registry is the model code's own extension point (`RWKV7_WKV_FUNCTIONS`); the entry keeps its name because
    the blocks pick their fast (non token-wise) linear path by that name. Returns False if it was already installed."""
    registry = sys.modules[type(model).__module__].RWKV7_WKV_FUNCTIONS
    inner = registry["chunked"]
    if getattr(inner, "_j5ft_fp32", False):
        return False

    def chunked_fp32(r, w_log, k, v, kk, a, state, **kwargs):
        with torch.autocast(device_type=r.device.type, enabled=False):
            return inner(r, w_log, k, v, kk, a, state, **kwargs)

    chunked_fp32._j5ft_fp32 = True
    registry["chunked"] = chunked_fp32
    return True


def prepare_trainable(model, wkv: str = "chunked"):
    """fp32 master weights, every parameter trainable, the fp32 WKV in place. Returns the model.
    `wkv`: "chunked" = the official PyTorch function (taken out of autocast); "cuda" = the fused kernel of
    j5ft.wkv_cuda (same recurrence, hand-written backward; 2026-11-27: the official function was 64% of a step)."""
    if model.config.wkv_implementation != "chunked":
        raise ValueError("training uses the chunked WKV (the token-by-token reference path is far too slow)")
    model.float()
    for p in model.parameters():
        p.requires_grad_(True)
    if wkv == "cuda":
        from j5ft.wkv_cuda import install_cuda_wkv
        install_cuda_wkv(model)
    elif wkv == "chunked":
        install_fp32_wkv(model)
    else:
        raise ValueError("wkv: chunked | cuda")
    return model.train()


class _Slot:
    """Stands in for the model's cache during ONE block call: the block reads its three state tensors from it and
    writes the new ones back (`Rwkv7Block.forward` only uses `read` and `write`)."""
    __slots__ = ("s",)

    def __init__(self, att, ffn, wkv):
        self.s = (att, ffn, wkv)

    def read(self, layer_idx):
        return self.s

    def write(self, layer_idx, att, ffn, wkv):
        self.s = (att, ffn, wkv)


def _run_block(block, h, v_first, att, ffn, wkv, keep):
    """One block as a pure function of tensors: (hidden, v_first, att shift, ffn shift, wkv state) in and out."""
    slot = _Slot(att, ffn, wkv)
    h, v_first, _ = block.forward(h, v_first, slot, keep, None)
    return (h, v_first) + slot.s


def fork(state, idx: torch.Tensor):
    """The state of the given batch rows (rows may repeat). Indexing is differentiable: gradients of every fork
    add up in the row they were taken from."""
    return [tuple(t[idx] for t in layer) for layer in state]


class TrainableRwkv:
    def __init__(self, model, code_token_ids: list[int], amp: bool | None = None, checkpointing: bool = True):
        """`amp`: bf16 autocast (default: on for CUDA). `checkpointing`: recompute each block in the backward pass
        instead of keeping its activations (only when gradients are on)."""
        self.model = model
        self.core = getattr(model, "rwkv7", model)
        self.lm_head = model.head
        self.code_ids = torch.tensor(code_token_ids, dtype=torch.long)
        self.amp = self.device.type == "cuda" if amp is None else bool(amp)
        self.checkpointing = bool(checkpointing)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    def trunk(self, ids: torch.Tensor, mask: torch.Tensor, state=None):
        """Embedding and all blocks. Returns (hidden states before `ln_out` [B, T, C], state after each row's last
        real token: one (att shift, ffn shift, wkv) per layer). `state` continues from an earlier call's."""
        with self._autocast():
            h = self.core.emb(ids)
            keep = mask[:, :, None].to(h.dtype)          # as the model's own forward: padding leaves the state alone
            v_first, new = None, []
            use_cp = self.checkpointing and torch.is_grad_enabled()
            for i, block in enumerate(self.core.blocks):
                att, ffn, wkv = state[i] if state is not None else (None, None, None)
                if use_cp:
                    h, v_first, att, ffn, wkv = checkpoint(_run_block, block, h, v_first, att, ffn, wkv, keep,
                                                           use_reentrant=False)
                else:
                    h, v_first, att, ffn, wkv = _run_block(block, h, v_first, att, ffn, wkv, keep)
                new.append((att, ffn, wkv))
        return h, new

    def logits_at(self, h: torch.Tensor, rows: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Full-vocabulary logits [N, V] in fp32 at (rows[i], pos[i])."""
        with self._autocast():
            top = self.core.ln_out(h[rows, pos])
        with torch.autocast(device_type=self.device.type, enabled=False):
            out = top.float() @ self.lm_head.weight.float().T
            if self.lm_head.bias is not None:
                out = out + self.lm_head.bias.float()
        return out

    def _readout(self, h, finals: list[int]):
        dev = h.device
        full = self.logits_at(h, torch.arange(len(finals), device=dev), torch.tensor(finals, dtype=torch.long, device=dev))
        return full[:, self.code_ids.to(dev)], torch.logsumexp(full, -1)

    def forward_batch(self, batch: list[RenderedRequest], max_ans_tokens: int | None = None,
                      max_seqs: int | None = None, fork_state: bool = True):
        """Option-code logits [N, n_codes] and the log-normaliser over the whole vocabulary [N] for every answer
        block of the batch, in batch order (request by request, answer by answer), plus the owner request and the
        answer index of every row. Gradients flow when they are enabled."""
        dev = self.device
        owner = [b for b, r in enumerate(batch) for _ in r.answers]
        qidx = [qi for r in batch for qi in range(len(r.answers))]
        answers = [a for r in batch for a in r.answers]
        codes, logz, order = [], [], []
        if fork_state:
            ids, mask = _pad([r.preamble for r in batch], dev)
            _, state = self.trunk(ids, mask)
            for g in length_groups([len(a.ids) for a in answers], max_ans_tokens, max_seqs, spread=ANSWER_SPREAD):
                st = fork(state, torch.tensor([owner[i] for i in g], dtype=torch.long, device=dev))
                ids, mask = _pad([answers[i].ids for i in g], dev)
                h, _ = self.trunk(ids, mask, st)
                c, z = self._readout(h, [answers[i].final for i in g])
                codes.append(c); logz.append(z); order += g
        else:
            flats = [batch[owner[i]].preamble + answers[i].ids for i in range(len(answers))]
            for g in length_groups([len(f) for f in flats], max_ans_tokens, max_seqs, spread=ANSWER_SPREAD):
                ids, mask = _pad([flats[i] for i in g], dev)
                h, _ = self.trunk(ids, mask)
                c, z = self._readout(h, [len(batch[owner[i]].preamble) + answers[i].final for i in g])
                codes.append(c); logz.append(z); order += g
        back = torch.empty(len(order), dtype=torch.long, device=dev)
        back[torch.tensor(order, dtype=torch.long, device=dev)] = torch.arange(len(order), device=dev)
        return torch.cat(codes)[back], torch.cat(logz)[back], owner, qidx

    # ---------------------------------------------------------------- evaluation: the interface of FrozenBackbone.read
    @torch.no_grad()
    def read(self, batch: list[RenderedRequest], want: tuple[str, ...] = ("code_logits",), to_cpu: bool = True,
             max_ans_tokens: int | None = None, max_seqs: int | None = None, prefix=None) -> list[QuestionFeatures]:
        if prefix is not None or any(w != "code_logits" for w in want):
            raise ValueError("the trainable path reads option-code logits only")
        codes, logz, owner, qidx = self.forward_batch(batch, max_ans_tokens, max_seqs)
        n_opt = [len(a.opt_end) for r in batch for a in r.answers]
        k = torch.tensor(n_opt, device=codes.device).unsqueeze(1)
        shown = codes.masked_fill(torch.arange(codes.shape[1], device=codes.device).unsqueeze(0) >= k, float("-inf"))
        mass = torch.exp(torch.logsumexp(shown, -1) - logz).tolist()
        codes = codes.cpu() if to_cpu else codes
        return [QuestionFeatures(req=owner[i], q=qidx[i], n_opt=n_opt[i], code_logits=codes[i], marker_mass=float(mass[i]))
                for i in range(len(owner))]

    def read_safe(self, batch: list[RenderedRequest], want: tuple[str, ...] = ("code_logits",), to_cpu: bool = True,
                  skip_single: bool = False, max_ans_tokens: int | None = None, max_seqs: int | None = None,
                  prefix=None) -> tuple[list[QuestionFeatures], list[int]]:
        """`read` with the out-of-memory fallback of FrozenBackbone.read_safe: the batch is halved until it fits."""
        try:
            return self.read(batch, want, to_cpu, max_ans_tokens, max_seqs, prefix), []
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1 and max_ans_tokens == 1 and not skip_single:
                raise
        torch.cuda.empty_cache()
        if len(batch) == 1:
            if max_ans_tokens == 1:
                return [], [0]
            return self.read_safe(batch, want, to_cpu, skip_single, max_ans_tokens=1, prefix=prefix)
        h = len(batch) // 2
        a, sa = self.read_safe(batch[:h], want, to_cpu, skip_single, max_ans_tokens, max_seqs, prefix)
        b, sb = self.read_safe(batch[h:], want, to_cpu, skip_single, max_ans_tokens, max_seqs, prefix)
        for f in b:
            f.req += h
        return a + b, sa + [h + i for i in sb]
