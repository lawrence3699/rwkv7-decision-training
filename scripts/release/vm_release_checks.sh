#!/bin/bash
# Real-model checks of the two release folders on the GGUF VM (2026-12-02), after vm_gguf.sh:
#   A the PyTorch release folder (unpacked from runs/relcheck/release_main.tgz, weights linked in) against the
#     evaluated engine on the same weights: same answers on 120 held-out requests + 3 hand-written ones (<= 1e-6),
#     with no project module and no kit loaded by the release folder;
#   B the GGUF release folder (runs/relcheck/release_gguf.tgz): its own build script builds rwkv7-score, and its runtime
#     answers the hand-written requests from one GGUF file; compared with A's PyTorch answers (top answers reported).
# Last line: "RELCHECK DONE" / "RELCHECK FAILED <step>".  jobs.start('relcheck', 'bash scripts/release/vm_release_checks.sh', token=False)
W=${W:-/content/jev-v4}; cd $W || exit 1
PY=$W/.venv/bin/python; FINAL=runs/ft29-main-v4/snap/final; R=$W/runs/relcheck; FX=runs/gguf/val/fixtures.jsonl; N=${N:-120}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
log() { echo "[relcheck] $* $(date '+%T')"; }
fail() { log "RELCHECK FAILED $*"; exit 1; }
mkdir -p $R/out
# ---- A
rm -rf $R/main && mkdir -p $R/main && tar xzf $R/release_main.tgz -C $R/main || fail untar_main
M=$R/main/RWKV7-Decision-2.9B; [ -f $M/rwkv7_decision.py ] || fail main_layout
ln -sf $W/$FINAL/model.safetensors $M/model.safetensors
PYTHONPATH=$W/src $PY scripts/release/release_runtime_check.py project $W/$FINAL $FX $N $R/out/project.json > $R/out/project.log 2>&1 || { tail -n 8 $R/out/project.log | cut -c1-300; fail project_engine; }
(cd /tmp && env -u PYTHONPATH $PY $W/scripts/release/release_runtime_check.py release $M $M $W/$FX $N $R/out/release.json) > $R/out/release.log 2>&1 || { tail -n 8 $R/out/release.log | cut -c1-300; fail release_runtime; }
$PY scripts/release/release_runtime_check.py compare $R/out/project.json $R/out/release.json $R/out/runtime_parity.json | sed 's/^/[relcheck] A /' || fail runtime_parity
(cd /tmp && env -u PYTHONPATH $PY $M/rwkv7_decision.py --model $M --state "Deploy log: step 4 failed with exit code 137. Memory limit 512 MiB." \
    --question "What should the agent do next?" --options '["retry", "raise_memory_limit", "roll_back", "ask_human"]') > $R/out/cli.json 2> $R/out/cli.err || { tail -n 6 $R/out/cli.err | cut -c1-300; fail cli; }
log "A command line: $(tr -d '\n' < $R/out/cli.json | cut -c1-260)"
# ---- B
if [ -f $R/release_gguf.tgz ]; then
  rm -rf $R/gguf && mkdir -p $R/gguf && tar xzf $R/release_gguf.tgz -C $R/gguf || fail untar_gguf
  Gd=$R/gguf/RWKV7-Decision-2.9B-GGUF; [ -f $Gd/rwkv7_decision_gguf.py ] || fail gguf_layout
  F=$(ls $W/runs/gguf/RWKV7-Decision-2.9B-${GGUF_FMT:-Q8_0}.gguf) || fail no_gguf
  (cd $Gd && LLAMA_CMAKE_FLAGS="-DGGML_CUDA=ON" sh build_rwkv7_score.sh /content/llama.cpp) > $R/out/gguf_build.log 2>&1 || { tail -n 10 $R/out/gguf_build.log | cut -c1-300; fail gguf_build; }
  (cd /tmp && env -u PYTHONPATH $PY $Gd/rwkv7_decision_gguf.py --gguf $F --state "Deploy log: step 4 failed with exit code 137. Memory limit 512 MiB." \
      --question "What should the agent do next?" --options '["retry", "raise_memory_limit", "roll_back", "ask_human"]') > $R/out/cli_gguf.json 2> $R/out/cli_gguf.err || { tail -n 6 $R/out/cli_gguf.err | cut -c1-300; fail gguf_cli; }
  log "B command line ($(basename $F)): $(tr -d '\n' < $R/out/cli_gguf.json | cut -c1-260)"
fi
log "RELCHECK DONE"
