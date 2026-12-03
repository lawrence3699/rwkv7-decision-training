"""macjev.export (see ../CONTRACTS.md).

text_only  - save_text_only(weights, out): HF Qwen3_5ForCausalLM without vision tower / MTP
convert    - GGUF F16 / Q8_0 / Q4_K_M (llama.cpp) and MLX bf16 / affine8-g64 / affine4-g64
scorers    - MLXScorer, LlamaCppScorer (Scorer protocol + shared-prefix score_state)
parity     - gate G5 vs the PyTorch FP32 reference (bf16 scored as context only, since 2026-09-24)
latency    - M1 Max latency benchmark vs Laya
cli        - python -m macjev.export.cli --weights ... --formats ... --out ...
release    - python -m macjev.export.release --export <out> --temperatures ... --parity ... --out <release>
"""
