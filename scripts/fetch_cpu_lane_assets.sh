#!/usr/bin/env bash
# Reproducibly fetch the CPU-lane assets used for TITAN's measured llama.cpp results.
# Downloads (not redistributed): llama.cpp source at a pinned commit and an Apache-2.0 GGUF model.
# Usage: scripts/fetch_cpu_lane_assets.sh /abs/path/to/titan-external
set -euo pipefail
DEST="${1:?usage: $0 /abs/path/to/titan-external}"
LLAMA_COMMIT=32da68d07783210475f622c2a9ac0dc004b3d570
MODEL_REPO=bartowski/SmolLM2-135M-Instruct-GGUF
MODEL_REV=09816acd5d99df7be770d85ea30822623dab342c
MODEL_FILE=SmolLM2-135M-Instruct-Q8_0.gguf
MODEL_SHA=5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83
TOK_REPO=HuggingFaceTB/SmolLM2-135M-Instruct
TOK_REV=12fd25f77366fa6b3b4b768ec3050bf629380bac

mkdir -p "$DEST/models" "$DEST/logs"
cd "$DEST"
if [ ! -d llama.cpp/.git ]; then
  git clone https://github.com/ggml-org/llama.cpp llama.cpp
fi
git -C llama.cpp fetch --depth 1 origin "$LLAMA_COMMIT" 2>/dev/null || true
git -C llama.cpp checkout --quiet "$LLAMA_COMMIT"
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp/build --target llama-server -j "$(nproc)"
git -C llama.cpp rev-parse HEAD > llama.cpp.commit

cd models
if [ ! -f "$MODEL_FILE" ]; then
  curl -sSL --fail -o "$MODEL_FILE.part" "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$MODEL_FILE"
  # verify before the file takes its final name, so a bad download is never mistaken for a good one later
  echo "$MODEL_SHA  $MODEL_FILE.part" | sha256sum -c - || { rm -f "$MODEL_FILE.part"; exit 1; }
  mv "$MODEL_FILE.part" "$MODEL_FILE"
fi
echo "$MODEL_SHA  $MODEL_FILE" | sha256sum -c -
mkdir -p tokenizer-SmolLM2-135M-Instruct
for f in tokenizer.json tokenizer_config.json special_tokens_map.json config.json; do
  curl -sSL --fail -o "tokenizer-SmolLM2-135M-Instruct/$f" "https://huggingface.co/$TOK_REPO/resolve/$TOK_REV/$f"
done
echo "assets ready under $DEST (llama.cpp $(cat ../llama.cpp.commit))"
