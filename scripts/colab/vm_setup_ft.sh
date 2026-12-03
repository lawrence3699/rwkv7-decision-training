#!/bin/bash
# Colab VM setup for the full fine-tune of RWKV7-G1l 2.9B (2026-11-27): vm_setup_j5.sh with the 2.9B model at its
# pinned commit and bitsandbytes (8-bit AdamW), then the checks the trainer relies on. Started detached, with the
# token:  jobs.start('setup', 'bash scripts/colab/vm_setup_ft.sh', token=True)   -- the first copy of this file is
# written by scripts/colab/cx.py --put. Log ends with "FTSETUP DONE" or "... FAILED <step>".
W=/content/jev-v4
export J5_MODEL=RWKV/RWKV7-G1l-2.9B-20261031 J5_REV=${J5_REV:-80a22af822eb49b5c5a370abccf7a4a365f0f863} J5_PIP_EXTRA="bitsandbytes ninja"
bash "$(dirname "$0")/vm_setup_j5.sh" || exit 1
cd $W || exit 1
fail() { echo "[setup] FTSETUP FAILED $* $(date '+%F %T')"; exit 1; }
.venv/bin/python -c "import bitsandbytes, torch; print('bitsandbytes', bitsandbytes.__version__, '| torch', torch.__version__)" || fail bitsandbytes
# the sampler's token counts must describe the corpus files that were just downloaded
.venv/bin/python - <<'PY' || fail stats
import json, os
for split in ("core", "mini"):
    s = json.load(open(f"configs/j5ft/stats_{split}.json")); f = f"data/pool-j5/head-corpus-v3/{split}.jsonl"
    assert s["bytes"] == os.path.getsize(f), f"{f}: {os.path.getsize(f)} bytes, the stats file says {s['bytes']}"
    print(f"stats ok: {split} {s['requests']:,} requests")
PY
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python - <<'PY' || fail model_files
from j5ft.ckpt import base_snapshot
from j5ft.model import MODEL_29B, REV_29B
import os
d = base_snapshot(MODEL_29B, REV_29B); assert d, "the base snapshot is not in the local cache"
print("base snapshot:", d, "|", sorted(os.listdir(d))[:6], "...")
PY
# training keeps about 65 GB on the card (step 1, 2026-11-27): only the 80 GB A100 will do
.venv/bin/python -c "import torch; g = torch.cuda.get_device_properties(0).total_memory / 2**30; print(f'gpu memory {g:.1f} GB'); assert g >= 75, 'this GPU is too small for the 2.9B full fine-tune'" || fail gpu_memory
# the fused CUDA WKV kernel (src/j5ft/cuda): compiled here with the VM's nvcc, then checked against the official
# function in fp64 (values and every gradient); training with model.wkv = "cuda" relies on it
nvcc --version | tail -n 2 || fail nvcc
PATH=$W/.venv/bin:/usr/local/cuda/bin:$PATH HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python scripts/j5/ft/test_wkv_cuda.py > logs/wkvtest.log 2>&1 \
  || { tail -n 20 logs/wkvtest.log; fail wkv_cuda; }
tail -n 6 logs/wkvtest.log
nproc; free -g | sed -n 2p; df -h /content | tail -n 1
echo "[setup] FTSETUP DONE $(date '+%F %T')"
