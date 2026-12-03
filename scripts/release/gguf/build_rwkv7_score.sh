#!/bin/sh
# Build rwkv7-score (rwkv7_score.cpp) against a llama.cpp checkout you supply.
#   sh build_rwkv7_score.sh /path/to/llama.cpp          -> ./build/rwkv7-score
# Stock libllama, no patches; needs a llama.cpp with RWKV-7 support (architecture "rwkv7") and the llama_memory_*
# API. Tested with the commit named in release_config.json (Linux / CUDA: LLAMA_CMAKE_FLAGS="-DGGML_CUDA=ON").
# If llama.cpp has no shared-library build yet, it is configured and built first (Metal on macOS).
# OUT=/some/path/rwkv7-score overrides the output file.
set -eu
LC=${1:?usage: sh build_rwkv7_score.sh /path/to/llama.cpp}
LC=$(cd "$LC" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-"$HERE/build/rwkv7-score"}
LIBDIR="$LC/build/bin"
if [ ! -f "$LIBDIR/libllama.dylib" ] && [ ! -f "$LIBDIR/libllama.so" ]; then
  cmake -S "$LC" -B "$LC/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF ${LLAMA_CMAKE_FLAGS:-}
  cmake --build "$LC/build" -j 8 --target llama
fi
if [ ! -f "$LIBDIR/libllama.dylib" ] && [ ! -f "$LIBDIR/libllama.so" ]; then
  LIBDIR=$(dirname "$(find "$LC/build" -name 'libllama.so' -o -name 'libllama.dylib' | head -n 1)")
fi
mkdir -p "$(dirname "$OUT")"
c++ -std=c++17 -O2 -Wall -Wno-unused-function \
  -I"$LC/include" -I"$LC/ggml/include" -I"$LC/vendor" \
  "$HERE/rwkv7_score.cpp" -o "$OUT" \
  -L"$LIBDIR" -lllama -lggml -lggml-base -Wl,-rpath,"$LIBDIR"
echo "$OUT"
