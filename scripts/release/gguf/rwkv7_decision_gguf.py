"""RWKV7-Decision-2.9B-GGUF: typed decisions (true/false, choice, score) with llama.cpp.

Runtime for RWKV-Agent-Lab/RWKV7-Decision-2.9B-GGUF (Apache-2.0). Everything that decides what the model sees and
how its logits become probabilities is the code of the PyTorch model, shipped unchanged under src/: the text
rendering, the option codes, the option orders and the calibrated temperatures (jev_readout.json). Only the forward
pass differs: instead of PyTorch it is `rwkv7-score` (rwkv7_score.cpp, stock libllama), which reads the state once,
copies the recurrent state per answer part and returns the logits of the option-code tokens.

    sh build_rwkv7_score.sh /path/to/llama.cpp
    python rwkv7_decision_gguf.py --gguf RWKV7-Decision-2.9B-Q8_0.gguf --state "..." --question "Is it urgent?"

    from rwkv7_decision_gguf import Rwkv7DecisionGGUF
    m = Rwkv7DecisionGGUF("RWKV7-Decision-2.9B-Q8_0.gguf")           # ngl=999: every layer on the GPU when there is one
    m.ask(state, "Which team?", options=["billing", "tech"])
    m.decide(state, {"q1": {"type": "noul", "instructions": "..."}, "q2": {...}})   # the state is read once

Needs torch (CPU build is enough: used for a softmax and for tensors) and numpy; no transformers. The tokenizer is
the RWKV World vocabulary (rwkv_vocab_v20230424.txt, greedy longest match), the one inside the GGUF files.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
READOUT = "jev_readout.json"
VOCAB = "rwkv_vocab_v20230424.txt"


class RwkvWorldTokenizer:
    """RWKV World tokenizer: greedy longest match over UTF-8 bytes (vocabulary v20230424, ids 1..65529)."""

    def __init__(self, vocab_path: str | Path):
        self.idx2token: dict[int, bytes] = {}
        with open(vocab_path, "r", encoding="utf-8", newline="") as f:
            for line in f.read().split("\n"):
                line = line.rstrip("\r")
                if not line:
                    continue
                a, b = line.index(" "), line.rindex(" ")
                idx, tok, n = int(line[:a]), ast.literal_eval(line[a + 1:b]), int(line[b + 1:])
                tok = tok.encode("utf-8") if isinstance(tok, str) else tok
                if not isinstance(tok, bytes) or len(tok) != n:
                    raise ValueError(f"bad vocabulary line {idx}")
                self.idx2token[idx] = tok
        self.token2idx = {t: i for i, t in self.idx2token.items()}
        self.max_len = max(len(t) for t in self.token2idx)
        self.by_first: dict[int, list[int]] = {}
        for t in self.token2idx:                                  # lengths available for every first byte, longest first
            self.by_first.setdefault(t[0], set()).add(len(t))
        self.by_first = {k: sorted(v, reverse=True) for k, v in self.by_first.items()}

    def encode(self, text: str) -> list[int]:
        src, out, i, n = text.encode("utf-8"), [], 0, 0
        n = len(src)
        while i < n:
            for length in self.by_first[src[i]]:
                if i + length <= n:
                    tok = self.token2idx.get(src[i:i + length])
                    if tok is not None:
                        out.append(tok); i += length
                        break
            else:
                raise ValueError(f"byte {src[i]} at {i} has no token")
        return out


class ScoreServer:
    """The rwkv7-score process (JSON lines on stdin / stdout)."""

    def __init__(self, binary: str | Path, gguf: str | Path, ngl: int = 999, threads: int = 8, n_ctx: int = 131072, n_batch: int = 2048):
        cmd = [str(binary), "--model", str(gguf), "--ngl", str(ngl), "--threads", str(threads), "--n-ctx", str(n_ctx), "--n-batch", str(n_batch)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.proc.stdout.readline()
        self.info = json.loads(line) if line.strip() else {"ready": False, "error": "no answer from rwkv7-score"}
        if not self.info.get("ready") or self.info.get("protocol") != "rwkv7-score-v1":
            raise RuntimeError(f"rwkv7-score did not start: {self.info}")

    def ask(self, req: dict) -> dict:
        self.proc.stdin.write(json.dumps(req) + "\n"); self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("rwkv7-score ended")
        out = json.loads(line)
        if "error" in out:
            raise RuntimeError("rwkv7-score: " + out["error"])
        return out

    def close(self):
        try:
            self.proc.stdin.write('{"cmd":"quit"}\n'); self.proc.stdin.flush(); self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()


def _scorer_modules():
    """src/ of the PyTorch model (unchanged). It is written as an engine of the Decision Index kit; without the kit
    the two base names it takes from the kit are provided here."""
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

        pkg, eng = types.ModuleType("decision_index"), types.ModuleType("decision_index.engines")
        eng.Engine, eng.Unsupported = Engine, Unsupported
        pkg.engines = eng
        sys.modules["decision_index"], sys.modules["decision_index.engines"] = pkg, eng
    import j5head.backbone as backbone
    import j5head.di_engine as di_engine
    import j5head.predict as predict
    return backbone, predict, di_engine


class _LlamaBackbone:
    """What j5head.predict.Predictor asks of its backbone, answered by rwkv7-score: one request = the preamble read
    once + one fork per answer part; the option-code logits at each part's final position."""

    def __init__(self, server: ScoreServer, code_token_ids: list[int], features_cls):
        import torch
        self.torch, self.server, self.code_ids, self.F = torch, server, list(code_token_ids), features_cls
        self.device = torch.device("cpu")

    def read_safe(self, batch, want=("code_logits",), to_cpu=True, skip_single=False, max_ans_tokens=None, max_seqs=None, prefix=None):
        if prefix is not None or tuple(want) != ("code_logits",):
            raise ValueError("the llama.cpp runtime reads option-code logits only (no worked-example prefix, no output block)")
        torch, feats = self.torch, []
        for r, rr in enumerate(batch):
            req = {"prefix": rr.preamble, "keep_prefix": False,
                   "questions": [{"ids": a.ids, "final": a.final, "rows": self.code_ids} for a in rr.answers]}
            res = self.server.ask(req)["results"]
            for qi, (a, x) in enumerate(zip(rr.answers, res)):
                if not x["finite"]:
                    raise FloatingPointError("non-finite logits from rwkv7-score")
                z = torch.tensor(x["logits"], dtype=torch.float32)
                n_opt = len(a.opt_end)
                mass = float(torch.exp(torch.logsumexp(z[:n_opt].double(), -1) - x["lse"]))
                feats.append(self.F(req=r, q=qi, n_opt=n_opt, code_logits=z, marker_mass=mass))
        return feats, []


class Rwkv7DecisionGGUF:
    def __init__(self, gguf: str | Path, binary: str | Path | None = None, model_dir: str | Path | None = None,
                 orders: str | None = None, ngl: int = 999, threads: int = 8, n_ctx: int = 131072):
        """gguf: one of this repository's .gguf files. binary: rwkv7-score (default ./build/rwkv7-score).
        model_dir: the folder with jev_readout.json, ft_manifest.json and the vocabulary (default: this file's folder).
        orders: None = the readout's default ("given,reverse"), or "given"."""
        import torch
        backbone, predict, di_engine = _scorer_modules()
        d = Path(model_dir) if model_dir else HERE
        rd = json.load(open(d / READOUT)); man = json.load(open(d / "ft_manifest.json"))
        self.tok = RwkvWorldTokenizer(d / VOCAB)
        self.server = ScoreServer(binary or HERE / "build" / "rwkv7-score", gguf, ngl=ngl, threads=threads, n_ctx=n_ctx)
        order_names = tuple(o for o in str(orders or rd.get("orders") or "given").split(",") if o)

        class _Shape(torch.nn.Module):                         # the predictor only asks for a device and the layer count
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
                self.config = types.SimpleNamespace(num_hidden_layers=int(man.get("layers") or 0) or 32, hidden_size=0)

        pred = predict.Predictor(_Shape(), self.tok.encode, head=None, report=str(d / READOUT),
                                 layout=rd.get("layout") or man.get("layout"), cue=rd.get("cue") or man.get("cue"),
                                 orders=order_names, max_tokens=di_engine.CTX_LIMIT, max_ans_tokens=None,
                                 opt_rule=rd.get("opt_rule") or man.get("opt_rule"))
        pred.bb = _LlamaBackbone(self.server, pred.bb.code_ids.tolist(), backbone.QuestionFeatures)
        # the request handling (question parsing, state serialisation, two rounds over 255 options, the response) is
        # the PyTorch engine's own __call__, on an engine object that holds this predictor instead of a torch model
        eng = di_engine.J5Engine.__new__(di_engine.J5Engine)
        eng.options, eng.name = {}, "rwkv7-decision-2.9b-gguf"
        eng.orders, eng.large, eng.over_limit, eng.pred = order_names, "two_round", "answer", pred
        eng.device = torch.device("cpu")
        eng.stats = {"requests": 0, "over_limit": 0, "shorter_layout": 0, "two_round_questions": 0}
        eng.provenance = {"gguf": Path(gguf).name, "scorer": self.server.info.get("protocol"), "llama": self.server.info.get("desc"),
                          "layout": pred.layout, "cue": pred.cue, "opt_rule": pred.opt_rule, "orders": list(order_names),
                          "temperature": pred.temps, "weights_sha256_of_the_source_model": man.get("weights_sha256")}
        self.engine = eng

    def decide(self, state, questions: dict) -> dict:
        response, info = self.engine(state=state, questions=questions)
        return {**response, "info": info}

    def ask(self, state, question: str, options=None, levels=None, descriptions: dict | None = None) -> dict:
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

    def close(self):
        self.server.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ask an RWKV7-Decision-2.9B GGUF file one typed question about a state.")
    ap.add_argument("--gguf", required=True); ap.add_argument("--binary", default=None)
    ap.add_argument("--state", required=True, help="text, or the path of a .txt / .json file")
    ap.add_argument("--question", required=True)
    ap.add_argument("--options", default=None, help='choice: JSON list ["a", "b"] or object {"a": "description", ...}')
    ap.add_argument("--levels", default=None, help='score: JSON list of ordered levels')
    ap.add_argument("--orders", default=None); ap.add_argument("--ngl", type=int, default=999); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    state = a.state
    p = Path(a.state)
    if len(a.state) < 1024 and p.is_file():
        state = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            state = json.loads(state)
    m = Rwkv7DecisionGGUF(a.gguf, binary=a.binary, orders=a.orders, ngl=a.ngl, threads=a.threads)
    try:
        out = m.ask(state, a.question, options=json.loads(a.options) if a.options else None,
                    levels=json.loads(a.levels) if a.levels else None)
    finally:
        m.close()
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
