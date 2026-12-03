"""RWKV7-Decision-2.9B: typed decisions (true/false, choice, score) about a text or JSON state, with PyTorch.

Runtime for RWKV-Agent-Lab/RWKV7-Decision-2.9B (Apache-2.0). It calls the scorer this model was fine-tuned,
calibrated and evaluated with, shipped unchanged under src/ (sha256 of every module in manifest.json):
one text rendering -> the state is read once -> the recurrent state is forked per question and option order ->
the model's own next-token logits over single-token option codes -> softmax with the calibrated temperature of the
question's type (jev_readout.json). This file adds no arithmetic of its own.

    python rwkv7_decision.py --state "Order #1832 arrived damaged." --question "Is the customer asking for a refund?"
    python rwkv7_decision.py --state state.json --question "Which team?" --options '{"billing": null, "tech": null}'

    from rwkv7_decision import Rwkv7Decision
    m = Rwkv7Decision(".")                                   # this folder; bfloat16 on CUDA when there is a GPU
    m.ask(state, "Is the task finished?")                    # true/false: {"type": "noul", "noul": P(true)}
    m.ask(state, "Which team?", options=["billing", "tech"])  # choice: a probability for every option
    m.ask(state, "How urgent?", levels=["low", "medium", "high"])   # score: a distribution over ordered levels
    m.decide(state, {"q1": {"type": "choice", "instructions": "...", "criteria": {"a": "...", "b": "..."}},
                     "q2": {"type": "noul", "instructions": "..."}})  # several questions, the state is read once

Defaults are the evaluated ones: both option orders are read and their probabilities averaged (jev_readout.json ->
orders; `orders="given"` reads one order: about half the work in the answer part, slightly lower accuracy).
Text only. Nothing is generated and nothing is truncated; a request longer than the 34,304-token context the base
model was trained with is still answered, outside what was evaluated.
Needs torch, transformers >= 5.15 and numpy; no other part of the training code.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "RWKV-Agent-Lab/RWKV7-Decision-2.9B"
READOUT = "jev_readout.json"


def _reference_engine():
    """The evaluated scorer (src/j5ft/di_engine.py:FtEngine). It is written as an engine of the Decision Index kit;
    without the kit installed, the two base names it takes from the kit are provided here."""
    if str(HERE / "src") not in sys.path:
        sys.path.insert(0, str(HERE / "src"))
    try:
        import decision_index.engines  # noqa: F401
    except ImportError:
        class Unsupported(ValueError):
            pass

        class Engine:
            name = "engine"
            provenance: dict = {}
            latency = ""

            def __init__(self, **options):
                self.options = options

            def runtime(self):
                return {}

            def synchronize(self):
                pass

            def close(self):
                pass

        pkg, eng = types.ModuleType("decision_index"), types.ModuleType("decision_index.engines")
        eng.Engine, eng.Unsupported = Engine, Unsupported
        pkg.engines = eng
        sys.modules["decision_index"], sys.modules["decision_index.engines"] = pkg, eng
    from j5ft.di_engine import FtEngine
    return FtEngine


class Rwkv7Decision:
    def __init__(self, model_dir: str | Path | None = None, device: str | None = None, orders: str | None = None,
                 max_ans_tokens: int = 8000, **options):
        """model_dir: a folder with this repository's files (default: the folder of this file).
        device: "cuda" / "cpu" (default: CUDA when available). orders: None = the readout's default
        ("given,reverse"), or "given". max_ans_tokens: answer parts are read this many padded tokens at a time
        (memory only). Further options go to the scorer unchanged."""
        import torch
        model_dir = Path(model_dir) if model_dir else HERE
        if not (model_dir / "ft_manifest.json").exists():
            raise FileNotFoundError(f"{model_dir} does not look like the model folder (no ft_manifest.json)")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        kw = dict(model=str(model_dir), readout=str(model_dir / READOUT), device=device, max_ans_tokens=str(max_ans_tokens), **options)
        if orders:
            kw["orders"] = orders
        self.engine = _reference_engine()(**kw)
        self.model_dir = model_dir

    @classmethod
    def from_pretrained(cls, repo_id: str = REPO, revision: str | None = None, **kw) -> "Rwkv7Decision":
        """Download the repository (once) and load it. The code that runs is the copy next to this file."""
        from huggingface_hub import snapshot_download
        return cls(snapshot_download(repo_id, revision=revision), **kw)

    @property
    def provenance(self) -> dict:
        return self.engine.provenance

    def decide(self, state, questions: dict) -> dict:
        """state: text, or a JSON object / array. questions: {id: {"type", "instructions", "criteria"}} with
        type "noul" (criteria optional: {"true": ..., "false": ...}), "choice" (criteria: {option: description or
        null}) or "score" (criteria: ordered list of levels). Returns {"model", "answers": {id: ...}, "usage"}."""
        response, info = self.engine(state=state, questions=questions)
        return {**response, "info": info}

    def ask(self, state, question: str, options=None, levels=None, descriptions: dict | None = None) -> dict:
        """One question. options (list, or {option: description}) -> choice; levels (ordered list) -> score;
        neither -> true/false, where descriptions may explain {"true": ..., "false": ...}."""
        if options is not None and levels is not None:
            raise ValueError("options or levels, not both")
        if options is not None:
            crit = dict(options) if isinstance(options, dict) else {str(o): None for o in options}
            q = {"type": "choice", "instructions": question, "criteria": crit}
        elif levels is not None:
            q = {"type": "score", "instructions": question, "criteria": list(levels)}
        else:
            q = {"type": "noul", "instructions": question}
            if descriptions:
                q["criteria"] = descriptions
        return self.decide(state, {"q": q})["answers"]["q"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ask RWKV7-Decision-2.9B one typed question about a state.")
    ap.add_argument("--model", default=None, help="model folder (default: the folder of this file)")
    ap.add_argument("--state", required=True, help="text, or the path of a .txt / .json file")
    ap.add_argument("--question", required=True)
    ap.add_argument("--options", default=None, help='choice: JSON list ["a", "b"] or object {"a": "description", ...}')
    ap.add_argument("--levels", default=None, help='score: JSON list of ordered levels ["low", "medium", "high"]')
    ap.add_argument("--orders", default=None, help='"given" reads one option order (default: the readout\'s, both)')
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    state = a.state
    p = Path(a.state)
    if len(a.state) < 1024 and p.is_file():
        state = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            state = json.loads(state)
    m = Rwkv7Decision(a.model, device=a.device, orders=a.orders)
    out = m.ask(state, a.question, options=json.loads(a.options) if a.options else None,
                levels=json.loads(a.levels) if a.levels else None)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
