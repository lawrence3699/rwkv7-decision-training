"""Exponential moving average of the float32 master weights, kept on the training device."""
from __future__ import annotations

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999, warmup: bool = True, device="model"):
        self.decay, self.warmup = float(decay), bool(warmup)
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        params = dict(model.named_parameters())
        self.shadow = [params[n].detach().float().to("cpu" if device == "cpu" else params[n].device, copy=True)
                       for n in self.names]
        self.updates = 0

    def current_decay(self) -> float:
        """With warmup: min(decay, (1+n)/(10+n)); otherwise the fixed decay."""
        if not self.warmup:
            return self.decay
        n = self.updates
        return min(self.decay, (1.0 + n) / (10.0 + n))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.current_decay()
        params = dict(model.named_parameters())
        # Process parameters separately on CPU; avoid a second whole-model copy.
        if self.shadow and self.shadow[0].device != params[self.names[0]].device:
            for n, s in zip(self.names, self.shadow):
                s.lerp_(params[n].detach().float().to(s.device), 1.0 - d)
        else:
            cur = [params[n].detach().float() for n in self.names]
            torch._foreach_lerp_(self.shadow, cur, 1.0 - d)
        self.updates += 1

    @torch.no_grad()
    def swap_into(self, model: torch.nn.Module) -> list[torch.Tensor]:
        """Load EMA weights into the model; return the raw weights for ``restore``."""
        params = dict(model.named_parameters())
        backup = [params[n].detach().to(s.device, copy=True) for n, s in zip(self.names, self.shadow)]
        for n, s in zip(self.names, self.shadow):
            params[n].copy_(s)
        return backup

    @torch.no_grad()
    def restore(self, model: torch.nn.Module, backup: list[torch.Tensor]) -> None:
        params = dict(model.named_parameters())
        for n, b in zip(self.names, backup):
            params[n].copy_(b)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "warmup": self.warmup, "updates": self.updates,
                "names": list(self.names), "shadow": [s.detach().cpu() for s in self.shadow]}

    def load_state_dict(self, state: dict) -> None:
        if list(state["names"]) != self.names:
            raise ValueError("EMA parameter names differ from the model")
        self.decay, self.warmup, self.updates = state["decay"], state["warmup"], state["updates"]
        for s, v in zip(self.shadow, state["shadow"]):
            s.copy_(v.to(s.device, s.dtype))

    def named_tensors(self) -> dict[str, torch.Tensor]:
        return dict(zip(self.names, self.shadow))
