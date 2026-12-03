"""RWKV7-Decision-7.2B-OutputBlock: typed decisions (true/false, choice, score) from the FROZEN RWKV7-G1l 7.2B model
plus a small trained output block, with PyTorch.

Runtime for RWKV-Agent-Lab/RWKV7-Decision-7.2B-OutputBlock (Apache-2.0). The 7.2B backbone is not in this repository:
it is downloaded from RWKV/RWKV7-G1l-7.2B-20261031 at the commit the block was trained on (readout.json -> revision)
and used unchanged; that repository ships model code that is executed (trust_remote_code). This file calls the
scorer under src/ (sha256 of every module in manifest.json): the project's current modules, the same ones as in
RWKV-Agent-Lab/RWKV7-Decision-2.9B. The block was evaluated with the 2026-11-26 version of them; the two versions were
checked to give the same probabilities on a small test model (validation/release_checks.json).
One text rendering -> the state is read once -> the recurrent state is forked per question -> the model's own
next-token logits over single-token option codes, plus the block's correction computed from hidden states of six
layers (output_block.pt) -> softmax with the temperature of the question's type (readout.json).
This file adds no arithmetic of its own.

    python rwkv7_output_block.py --state "Order #1832 arrived damaged." --question "Is the customer asking for a refund?"
    python rwkv7_output_block.py --state state.json --question "Which team?" --options '{"billing": null, "tech": null}'
    python rwkv7_output_block.py --no-block --state ... --question ...     # the same backbone without the block

    from rwkv7_output_block import Rwkv7OutputBlock
    m = Rwkv7OutputBlock(".")                                # this folder; the backbone in bfloat16 on CUDA
    m.ask(state, "Is the task finished?")                    # true/false: {"type": "noul", "noul": P(true)}
    m.ask(state, "Which team?", options=["billing", "tech"])  # choice: a probability for every option
    m.ask(state, "How urgent?", levels=["low", "medium", "high"])   # score: a distribution over ordered levels
    m.decide(state, {"q1": {"type": "choice", "instructions": "...", "criteria": {"a": "...", "b": "..."}},
                     "q2": {"type": "noul", "instructions": "..."}})  # several questions, the state is read once
    base = Rwkv7OutputBlock(".", block=False)                # the untrained readout: the comparison column of the card

Defaults are the evaluated ones: one option order, as given (`orders="given,reverse"` reads both orders and averages
the probabilities: one more fork per question). Text only. Nothing is generated and nothing is truncated; a request
longer than the 34,304-token context the backbone was trained with is still answered, outside what was evaluated.
Needs a CUDA GPU that holds the 7.2B backbone in bfloat16 (a download of about 14.4 GB), torch, transformers >= 5.15
and numpy; no other part of the training code.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "RWKV-Agent-Lab/RWKV7-Decision-7.2B-OutputBlock"
WEIGHTS = "output_block.pt"
READOUT = "readout.json"


def _reference_engine():
    """The scorer (src/j5head/di_engine.py:J5Engine). It is written as an engine of the Decision Index kit;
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
    from j5head.di_engine import J5Engine
    return J5Engine


def _listed(folder: Path) -> dict:
    """What manifest.json records for the block's weight file ({} when the folder has no manifest)."""
    man = folder / "manifest.json"
    return (json.load(open(man)).get("files") or {}).get(WEIGHTS) or {} if man.exists() else {}


class Rwkv7OutputBlock:
    def __init__(self, block_dir: str | Path | None = None, device: str | None = None, orders: str | None = None,
                 block: bool = True, max_ans_tokens: int = 16000, **options):
        """block_dir: a folder with this repository's files (default: the folder of this file).
        device: "cuda" / "cpu" (default: CUDA when available). orders: None = "given" (the evaluated default), or
        "given,reverse". block=False: the backbone's own readout in the same rendering, without the output block and
        without its temperature. max_ans_tokens: answer parts are read this many padded tokens at a time (memory
        only). Further options go to the scorer unchanged."""
        import torch
        block_dir = Path(block_dir) if block_dir else HERE
        if not (block_dir / READOUT).exists():
            raise FileNotFoundError(f"{block_dir} does not look like the block's folder (no {READOUT})")
        readout = json.load(open(block_dir / READOUT))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        kw = dict(model=readout["model"], revision=readout["revision"], device=device, max_ans_tokens=str(max_ans_tokens))
        own = block and "head" not in options              # the weight file of this folder, checked against the manifest
        if block:
            kw.update(head=str(block_dir / WEIGHTS), report=str(block_dir / READOUT))
        else:                                              # the rendering the block was trained on, nothing else
            kw.update(layout=readout["layout"], cue=readout["cue"], opt_rule=readout["opt_rule"])
        if orders:
            kw["orders"] = orders
        kw.update(options)
        listed = _listed(block_dir) if own else {}
        if own:
            size = (block_dir / WEIGHTS).stat().st_size
            if listed and size != listed["bytes"]:
                raise OSError(f"{block_dir / WEIGHTS} has {size:,} bytes, manifest.json says {listed['bytes']:,}: "
                              "an incomplete download, or a git-lfs pointer instead of the file")
        self.engine = _reference_engine()(**kw)
        if listed and self.engine.provenance["output_block"]["sha256"] != listed["sha256"]:
            raise OSError(f"{block_dir / WEIGHTS} is not the file listed in manifest.json (sha256 differs)")
        if self.engine.provenance.get("output_block"):     # the scorer counts trainable weights; a loaded block is frozen
            self.engine.provenance["output_block"]["trained_parameters"] = sum(
                p.numel() for p in self.engine.pred.head.parameters())
        self.engine.name = "rwkv7-g1l-7.2b" + ("+output-block" if block else "")
        self.block_dir = block_dir

    @classmethod
    def from_pretrained(cls, repo_id: str = REPO, revision: str | None = None, **kw) -> "Rwkv7OutputBlock":
        """Download this repository (once) and load it; the backbone is downloaded separately, from its own
        repository. The code that runs is the copy next to this file."""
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
    ap = argparse.ArgumentParser(description="Ask the frozen RWKV7-G1l 7.2B model + output block one typed question about a state.")
    ap.add_argument("--block-dir", default=None, help="the block's folder (default: the folder of this file)")
    ap.add_argument("--state", required=True, help="text, or the path of a .txt / .json file")
    ap.add_argument("--question", required=True)
    ap.add_argument("--options", default=None, help='choice: JSON list ["a", "b"] or object {"a": "description", ...}')
    ap.add_argument("--levels", default=None, help='score: JSON list of ordered levels ["low", "medium", "high"]')
    ap.add_argument("--orders", default=None, help='"given,reverse" reads both option orders (default: "given")')
    ap.add_argument("--no-block", action="store_true", help="the backbone's own readout, without the output block")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    state = a.state
    p = Path(a.state)
    if len(a.state) < 1024 and p.is_file():
        state = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            state = json.loads(state)
    m = Rwkv7OutputBlock(a.block_dir, device=a.device, orders=a.orders, block=not a.no_block)
    out = m.ask(state, a.question, options=json.loads(a.options) if a.options else None,
                levels=json.loads(a.levels) if a.levels else None)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
