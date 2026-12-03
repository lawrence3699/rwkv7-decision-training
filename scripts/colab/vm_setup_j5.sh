#!/bin/bash
# Colab VM setup for the next-generation Jev output block (RWKV7-G1l 7.2B, frozen backbone). 2026-11-26.
# uv venv (Python 3.12) with pinned packages + head corpus v3 and code from the private HF dataset + the pinned
# backbone. Started DETACHED from the kernel (see docs/COLAB_RUNBOOK.md); HF_TOKEN is inherited from the kernel
# env (scripts/colab/set_token.py), never written. Log: /content/jev-v4/logs/setup.log; ends with "SETUP DONE"
# or "SETUP FAILED <step>".
W=/content/jev-v4
REPO=${J5_REPO:-YOUR_HF_USER/jev-next-rwkv-head-corpus}
MODEL=${J5_MODEL:-RWKV/RWKV7-G1l-7.2B-20261031}
REV=${J5_REV:-100541a755612fa970f77e04c17d3b25ff7d9d29}
mkdir -p $W/logs $W/runs $W/cache && cd $W || exit 1
log() { echo "[setup] $* $(date '+%F %T')"; }
fail() { log "SETUP FAILED $*"; exit 1; }
log start
[ -n "${HF_TOKEN:-}" ] || fail "HF_TOKEN not in env"
export HF_HUB_DISABLE_TELEMETRY=1 UV_LINK_MODE=copy
unset UV_SYSTEM_PYTHON PYTHONPATH          # Colab sets both; uv would install into the system Python otherwise

# 1) corpus + code, and the backbone, download in the background (the kernel's python has huggingface_hub)
( python3 - "$REPO" "$MODEL" "$REV" <<'PY'
import os, sys, time
from huggingface_hub import snapshot_download
repo, model, rev = sys.argv[1:4]
t = time.time()
snapshot_download(repo, repo_type="dataset", local_dir="dl", token=os.environ["HF_TOKEN"],
                  ignore_patterns=["features/*", "blocks/*", "ckpt/*"])   # stored features (44 GB): scripts/colab/vm_fetch_features.py
print(f"corpus + code done {time.time() - t:.0f}s", flush=True)
t = time.time()
p = snapshot_download(model, revision=rev, token=os.environ["HF_TOKEN"])
print(f"backbone done {time.time() - t:.0f}s -> {p}", flush=True)
PY
) > logs/setup_download.log 2>&1 &
DL=$!

# 2) venv + pinned packages (driver 580 -> cu130, as on the v4 VMs)
if [ ! -x .venv/bin/python ]; then uv venv -q -p /usr/bin/python3.12 .venv || fail venv; fi
uv pip install -q --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 || fail torch
uv pip install -q --python .venv/bin/python transformers==5.17.0 tokenizers==0.23.3 safetensors==0.8.0 huggingface_hub==1.33.0 \
  numpy==2.5.4 accelerate || fail packages
if [ -n "${J5_PIP_EXTRA:-}" ]; then uv pip install -q --python .venv/bin/python $J5_PIP_EXTRA || fail extra_packages; fi
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GB')" || fail cuda
log "packages ok"

# 3) data + code: verify, unpack
wait $DL || { tail -n 5 logs/setup_download.log; fail download; }
cat logs/setup_download.log
(cd dl && sha256sum -c SHA256SUMS --quiet) || fail sha256
tar xzf dl/code.tar.gz || fail code_tar
mkdir -p data/pool-j5 && rm -rf data/pool-j5/head-corpus-v3 && mv dl/corpus-v3 data/pool-j5/head-corpus-v3 || fail corpus_move
log "data ok: $(wc -l < data/pool-j5/head-corpus-v3/core.jsonl) core requests, $(wc -l < data/pool-j5/head-corpus-v3/s0_probe.jsonl) probe requests"

# 4) the official tokenizer must reproduce the frozen option-code table, and the renderer must import
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python - "$MODEL" "$REV" <<'PY' || fail tokenizer
import sys
from transformers import AutoTokenizer
from j5head.loading import frozen_codes
from j5head.layout import CUES, DEFAULT_CUE, DEFAULT_OPTION_RULE, cue_mismatches
tok = AutoTokenizer.from_pretrained(sys.argv[1], revision=sys.argv[2], trust_remote_code=True)
enc = lambda s: tok.encode(s, add_special_tokens=False)
codes, _ = frozen_codes(enc)
assert not cue_mismatches(enc, codes, DEFAULT_CUE)
print(f"tokenizer ok: {len(codes)} option codes, default cue {DEFAULT_CUE}, option rule {DEFAULT_OPTION_RULE}")
PY
df -h /content | tail -n 1
log "SETUP DONE"
