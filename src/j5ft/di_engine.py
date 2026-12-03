"""Decision Index engine for a fine-tuned RWKV-7 model directory (exported by scripts/j5/ft/train_ft.py or
finalize_ft.py). Evaluation VM only: the DI suite is rebuilt there from its official sources, never uploaded.

    PYTHONPATH=src:di/kit python scripts/di_run_shard.py --engine j5ft.di_engine:FtEngine --shard 0 --of 1 \\
        --rows di/work/j5-reasoning10-n200.jsonl.gz --suite-dir di/suite-0.3 --out runs/di03-ft29/p100 \\
        --option model=runs/ft29-pilot/snap/p100 [--option readout=<final>/jev_readout.json] [--option orders=given,reverse]

The model answers through exactly the serving path of the untouched model (j5head.di_engine.J5Engine without an
output block: material read once, one fork per question and option order, option-code logits of its own LM head).
What differs is the label of the run: the provenance names the base model and commit, says that the backbone WAS
trained, and carries the export's manifest (run, step, raw or averaged weights, sha256 of the weights).

Options
    model     the model directory (required)
    readout   jev_readout.json written by finalize_ft.py: rendering, temperatures and the default option orders.
              Without it: the rendering stored in the export's manifest, temperature 1, one order.
              When the file says how its default orders were decided (`orders_decision`), the provenance repeats it
    orders    overrides the readout's default ("given", or a comma list of given,reverse,canonical)
    large, over_limit, max_ans_tokens, device, tiny_ref_dir    as J5Engine
    trim_gb   card memory housekeeping for several processes on one card (a full public run in parts): after a
              request, when this process holds more than trim_gb GB of card memory, the unused part is given back
              (torch.cuda.empty_cache). Without it a process keeps the memory of its longest request for good and
              five of them outgrow an 80 GB card. Changes no number: nothing but the allocator's cache is touched.
"""
from __future__ import annotations
import json
from pathlib import Path

import torch

from j5head.di_engine import J5Engine, _flag


class StockEngine(J5Engine):
    """The UNTRAINED model through J5Engine, unchanged; only the run's name follows the model (J5Engine's own name
    is the 7.2B's)."""

    def __init__(self, model=None, **options):
        if not model:
            raise ValueError("model = the repo of the untrained model")
        super().__init__(model=model, **options)
        self.name = "untrained-" + str(model).rstrip("/").split("/")[-1].lower()


class FtEngine(J5Engine):
    name = "jev-next-rwkv7-ft"

    def __init__(self, model=None, readout=None, orders=None, trim_gb=None, **options):
        if not model or not Path(model).is_dir():
            raise ValueError("model = a fine-tuned model directory (with ft_manifest.json)")
        man = json.load(open(Path(model) / "ft_manifest.json"))
        readout = _flag(readout)
        rd = json.load(open(readout)) if readout else {}
        for k in ("layout", "cue", "opt_rule"):          # the rendering is the one the weights were trained with
            options.setdefault(k, rd.get(k) or man.get(k))
        for k in ("head", "report", "revision", "fewshot", "prior"):
            options.pop(k, None)
        super().__init__(model=model, revision=None, report=readout, orders=_flag(orders) or rd.get("orders") or "given", **options)
        self.provenance.update(
            backbone=man.get("base"), backbone_revision=man.get("base_revision"), backbone_trained=True,
            fine_tune={k: man.get(k) for k in ("run", "which", "steps", "tokens", "progress", "averaged", "dtype",
                                               "weights_sha256", "exported")},
            # orders_decision: how the readout's default option orders were arrived at (the automatic rule of
            # finalize_ft.py, and a decision made by hand over it when there was one); a run's label carries it
            readout=None if not readout else {"file": Path(readout).name, "chosen_from": rd.get("chosen_from"),
                                              "orders_default": rd.get("orders"), "orders_decision": rd.get("orders_decision")})
        self.trim = None if _flag(trim_gb) is None else float(trim_gb) * 2 ** 30
        self.stats["memory_trims"] = 0

    def __call__(self, state, questions, images=(), prompt=None, **inputs):
        try:
            return super().__call__(state, questions, images=images, prompt=prompt, **inputs)
        finally:
            if self.trim is not None and self.device.type == "cuda" and torch.cuda.memory_reserved(self.device) > self.trim:
                torch.cuda.empty_cache()
                self.stats["memory_trims"] += 1
