#!/bin/bash
# after the baselines (job ftb): the step-1 profile and the smoke run again, with the fused CUDA WKV kernel
cd /content/jev-v4
while [ ! -f logs/ftb.rc ]; do sleep 5; done
echo "[ft2] baselines ended rc=$(cat logs/ftb.rc) $(date '+%T')"
export PATH=/content/jev-v4/.venv/bin:/usr/local/cuda/bin:$PATH HF_HUB_OFFLINE=1 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -rf runs/ft29-s1/train
.venv/bin/python scripts/j5/ft/profile_ft.py --out runs/ft29-s1/profile_cuda.json --wkv cuda --quick --micro 8192,12288,16384 --long 32768 2>&1 \
  | grep --line-buffered -av "Loading weights\|^\[W" | tee logs/ft_profile_cuda.log | cut -c1-400
echo "[ft2] profile done $(date '+%T')"
STEPS=smoke bash scripts/colab/phase_ft.sh
