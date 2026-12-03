---
license: apache-2.0
base_model: RWKV-Agent-Lab/RWKV7-Decision-2.9B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-classification
language:
  - en
  - zh
tags:
  - rwkv
  - rwkv7
  - gguf
  - llama.cpp
  - decision-model
  - decision-making
  - system-one
  - calibration
  - classification
---

# RWKV7-Decision-2.9B-GGUF

GGUF builds (⟨FORMATS⟩) of [RWKV-Agent-Lab/RWKV7-Decision-2.9B](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-2.9B)
for llama.cpp, with the runtime that turns them into typed decisions: give it a state (text or JSON) and typed
questions (true/false, choice, score); it returns a calibrated probability for every option. Nothing is generated.

The model card with results, training data and limits is the PyTorch repository's. This page is about the GGUF
files.

## Files

⟨FILE_TABLE⟩

<sub>Each GGUF file against the PyTorch model (bfloat16 on CUDA, the evaluated configuration) on ⟨N_GATE⟩ questions of
our own held-out rows (never Decision Index suite rows), both option orders, calibrated temperatures, all layers on a
CUDA GPU with llama.cpp `⟨LLAMA_COMMIT⟩`. dNLL = format − reference of the mean −log Σ<sub>gold</sub> p. The gates were
written down before any file was built (`validation/GGUF_GATES.md`); every number is in
`validation/parity.json`. ⟨LONG_NOTE⟩</sub>

⟨NOT_RELEASED⟩

## Use

The decision is not text generation: the answer is read from the logits of single-token option codes at one position
of a fixed rendering. `rwkv7_decision_gguf.py` does the rendering, the option orders and the calibration with the
PyTorch model's own code (`src/`, unchanged); the forward pass is `rwkv7-score` (`rwkv7_score.cpp`, stock libllama,
no patches), which reads the state once, copies the recurrent state for every answer part and returns the logits.

```bash
hf download RWKV-Agent-Lab/RWKV7-Decision-2.9B-GGUF --local-dir rwkv7-decision-gguf --include "*Q8_0.gguf" "*.py" "*.cpp" "*.sh" "*.json" "*.txt" "src/*"
cd rwkv7-decision-gguf && pip install -r requirements.txt
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout ⟨LLAMA_COMMIT_FULL⟩
sh build_rwkv7_score.sh llama.cpp                  # LLAMA_CMAKE_FLAGS="-DGGML_CUDA=ON" on Linux / CUDA; Metal on macOS
python rwkv7_decision_gguf.py --gguf RWKV7-Decision-2.9B-Q8_0.gguf \
       --state "My card was charged twice for order 1832." \
       --question "Which team should handle this?" --options '["billing", "tech", "sales"]'
```

```python
from rwkv7_decision_gguf import Rwkv7DecisionGGUF

m = Rwkv7DecisionGGUF("RWKV7-Decision-2.9B-Q8_0.gguf")        # ngl=999: every layer on the GPU when there is one
m.ask(state, "Is the customer asking for a refund?")           # {"type": "noul", "noul": P(true)}
m.ask(state, "Which team?", options=["billing", "tech"])       # a probability for every option
m.decide(state, {"q1": {"type": "choice", "instructions": "...", "criteria": {"a": None, "b": None}},
                 "q2": {"type": "noul", "instructions": "..."}})   # several questions, the state is read once
m.close()
```

Other llama.cpp front ends (llama-cli, llama-server, Ollama, LM Studio) can load the files as an RWKV-7 language
model, but they do not produce the decisions: use the runtime above.

## How the files were made

`gguf_prepare.py` writes the PyTorch weights under the tensor names llama.cpp's RWKV-7 converter maps (names only, no
value is changed); then llama.cpp's stock `convert_hf_to_gguf.py --outtype f16` and `llama-quantize`
(`release_config.json` has the commands and the commit). Before the real model, the whole chain was checked on a tiny
random RWKV-7 model in float32: the largest probability difference to PyTorch was 4e-7.

The scripts are public in [rwkv7-decision-training](https://github.com/lawrence3699/rwkv7-decision-training) under `scripts/release/` (`gguf_prepare.py`,
`gguf/gguf_parity.py`, `gguf/rwkv7_score.cpp`, `gguf/vm_gguf.sh`).

## Limits

- Text only; the limits of the PyTorch model apply (see its card).
- The parity figures are for llama.cpp `⟨LLAMA_COMMIT⟩` with all layers on a CUDA GPU. Other commits and backends
  were not measured.
- Lower-bit files answer a little differently from the PyTorch model on a few percent of the questions (the table
  above); when a decision is close, prefer Q8_0 or F16.

## Licence

Apache-2.0, as the PyTorch model and its base RWKV7-G1l 2.9B. Soft labels for part of the training rows were distilled
from TypeSafe Jev 1.14 via its public API (see the PyTorch repository's card); not affiliated with TypeSafe AI or
Jev. llama.cpp is MIT-licensed and is not included.
