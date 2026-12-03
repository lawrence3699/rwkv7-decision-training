#!/bin/bash
# GGUF builds of RWKV7-Decision-2.9B on a Colab GPU VM (2026-12-02), after vm_setup_j5.sh and the restore of
# runs/ft29-main-v4/snap/final. Third-party code (llama.cpp) is cloned and run HERE, on the VM, never on the laptop.
#   jobs.start('gguf', 'bash scripts/release/gguf/vm_gguf.sh', token=False)
# 1 llama.cpp at LLAMA_COMMIT: CUDA build (libllama, llama-quantize) + rwkv7-score
# 2 tiny random RWKV-7 model, float32: prepare -> convert -> rwkv7-score must reproduce PyTorch (<= 1e-4)   [stops]
# 3 the final weights: names for the converter (no value changed) -> F16 GGUF -> FORMATS with llama-quantize
# 4 fixtures (our own held-out rows) -> the PyTorch reference -> every GGUF -> parity.json with the gates of
#   runs/2026-12-02-ft29-v4-full/release-prep/GGUF_GATES.md
# Last line: "GGUF DONE" or "GGUF FAILED <step>". Results: runs/gguf/ (the .gguf files) and runs/gguf/val/.
W=${W:-/content/jev-v4}; cd $W || exit 1
PY=$W/.venv/bin/python; G=scripts/release/gguf; FINAL=${FINAL:-runs/ft29-main-v4/snap/final}; OUT=runs/gguf; LC=/content/llama.cpp
LLAMA_COMMIT=${LLAMA_COMMIT:-441df11f65ea0b6d0c72965aaf70c8241070ddcb}
FORMATS=${FORMATS:-"Q8_0 Q6_K Q5_K_M Q4_K_M"}; NAME=RWKV7-Decision-2.9B
export PYTHONPATH=$W/src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PATH=/usr/local/cuda/bin:$PATH
mkdir -p $OUT/val logs
log() { echo "[gguf] $* $(date '+%T')"; }
fail() { log "GGUF FAILED $*"; exit 1; }
NP=${NP:-$(nproc)}; CUDA=${GGUF_CUDA:-ON}

# ---- 1
if [ ! -x $LC/build/bin/llama-quantize ] || [ ! -f $LC/build/bin/libllama.so ]; then
  log "llama.cpp $LLAMA_COMMIT: clone + build (CUDA $CUDA) on $NP cores"
  [ -d $LC/.git ] || git clone -q https://github.com/ggml-org/llama.cpp $LC || fail clone
  (cd $LC && git fetch -q origin $LLAMA_COMMIT 2>/dev/null; git checkout -q $LLAMA_COMMIT) || fail checkout
  cmake -S $LC -B $LC/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=$CUDA -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF > logs/gguf_cmake.log 2>&1 || { tail -n 15 logs/gguf_cmake.log; fail cmake; }
  cmake --build $LC/build -j $NP --target llama llama-quantize > logs/gguf_build.log 2>&1 || { tail -n 25 logs/gguf_build.log; fail build; }
fi
(cd $LC && git log -1 --format='[gguf] llama.cpp %H %ci') || fail commit
LLAMA_CMAKE_FLAGS="-DGGML_CUDA=$CUDA" sh $G/build_rwkv7_score.sh $LC > logs/gguf_score_build.log 2>&1 || { tail -n 25 logs/gguf_score_build.log; fail scorer_build; }
BIN=$W/$G/build/rwkv7-score; [ -x $BIN ] || fail scorer_missing
# convert_hf_to_gguf.py uses the gguf-py next to it; nothing is installed into the VM's Python
log "built: $(ls $LC/build/bin | tr '\n' ' ' | cut -c1-200)"

# ---- 2
T=$OUT/tiny; rm -rf $T
$PY $G/gguf_tiny_check.py make $FINAL $T 2>&1 | tail -n 1 || fail tiny_make
$PY scripts/release/gguf_prepare.py --model $T/model --vocab $G/rwkv_vocab_v20230424.txt --out $T/src 2>&1 | tail -n 1 || fail tiny_prepare
$PY $LC/convert_hf_to_gguf.py $T/src --outtype f32 --outfile $T/tiny-F32.gguf > logs/gguf_tiny_convert.log 2>&1 || { tail -n 25 logs/gguf_tiny_convert.log; fail tiny_convert; }
$PY $G/gguf_parity.py fixtures --out $OUT/val/fixtures.jsonl 2>&1 | tail -n 1 || fail fixtures
# the gate: float32 on the CPU (no GPU visible to the scorer), where both sides compute in plain float32
CUDA_VISIBLE_DEVICES= TINY_NGL=0 $PY $G/gguf_tiny_check.py check $T $T/tiny-F32.gguf $BIN $G/rwkv_vocab_v20230424.txt $OUT/val/fixtures.jsonl 60 > logs/gguf_tiny_check.log 2>&1
grep '"tiny_check"' logs/gguf_tiny_check.log | tail -n 1 | cut -c1-400
grep -q '"tiny_check": "PASS"' logs/gguf_tiny_check.log || { tail -n 12 logs/gguf_tiny_check.log | cut -c1-300; fail tiny_check; }
cp logs/gguf_tiny_check.log $OUT/val/tiny_check_cpu.log
# reported, no gate: the same tiny model with every layer on the GPU (the CUDA backend's float32 matrix products are
# not bit-level float32: measured 3.4e-4 on this tiny model on 2026-12-02)
if [ "$CUDA" = "ON" ]; then
  TINY_NGL=999 $PY $G/gguf_tiny_check.py check $T $T/tiny-F32.gguf $BIN $G/rwkv_vocab_v20230424.txt $OUT/val/fixtures.jsonl 60 > logs/gguf_tiny_check_gpu.log 2>&1
  grep '"tiny_check"' logs/gguf_tiny_check_gpu.log | tail -n 1 | sed 's/"tiny_check": "[A-Z]*"/"tiny_on_gpu": "reported"/' | cut -c1-400
  cp logs/gguf_tiny_check_gpu.log $OUT/val/tiny_check_gpu.log
fi
[ "${TINY_ONLY:-0}" = "1" ] && { log "GGUF DONE (tiny only)"; exit 0; }

# ---- 3
[ -f $FINAL/model.safetensors ] || fail no_final_weights
if [ ! -f $OUT/$NAME-F16.gguf ]; then
  $PY scripts/release/gguf_prepare.py --model $FINAL --vocab $G/rwkv_vocab_v20230424.txt --out $OUT/src 2>&1 | tail -n 1 || fail prepare
  $PY $LC/convert_hf_to_gguf.py $OUT/src --outtype f16 --outfile $OUT/$NAME-F16.gguf > logs/gguf_convert.log 2>&1 || { tail -n 25 logs/gguf_convert.log; fail convert; }
  rm -rf $OUT/src
fi
log "F16: $(ls -la $OUT/$NAME-F16.gguf | awk '{print $5}') bytes"
for f in $FORMATS; do
  [ -f $OUT/$NAME-$f.gguf ] || $LC/build/bin/llama-quantize $OUT/$NAME-F16.gguf $OUT/$NAME-$f.gguf $f $NP > logs/gguf_quant_$f.log 2>&1 || { tail -n 12 logs/gguf_quant_$f.log; fail quantize_$f; }
  log "$f: $(ls -la $OUT/$NAME-$f.gguf | awk '{print $5}') bytes"
done
(cd $OUT && sha256sum $NAME-*.gguf > SHA256SUMS.txt) || fail sha256
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---- 4
cp $G/rwkv_vocab_v20230424.txt $FINAL/rwkv_vocab_v20230424.txt
[ -f $OUT/val/reference.json ] || $PY $G/gguf_parity.py reference --model $FINAL --fixtures $OUT/val/fixtures.jsonl --out $OUT/val/reference.json > logs/gguf_reference.log 2>&1 \
  || { tail -n 15 logs/gguf_reference.log | cut -c1-300; fail reference; }
tail -n 1 logs/gguf_reference.log | cut -c1-300
RUNS=""
for f in F16 $FORMATS; do
  [ -f $OUT/val/$f.json ] || $PY $G/gguf_parity.py gguf --gguf $OUT/$NAME-$f.gguf --binary $BIN --model-dir $FINAL --fixtures $OUT/val/fixtures.jsonl \
      --out $OUT/val/$f.json --threads $NP > logs/gguf_run_$f.log 2>&1 || { tail -n 15 logs/gguf_run_$f.log | cut -c1-300; fail run_$f; }
  tail -n 1 logs/gguf_run_$f.log | cut -c1-300
  RUNS="$RUNS $OUT/val/$f.json"
done
$PY $G/gguf_parity.py compare --reference $OUT/val/reference.json --runs $RUNS --fixtures $OUT/val/fixtures.jsonl --out $OUT/val/parity.json 2>&1 | sed 's/^/[gguf] /' | cut -c1-330
[ -f $OUT/val/parity.json ] || fail compare
(cd $LC && git rev-parse HEAD) > $OUT/val/llama_commit.txt
log "GGUF DONE"
