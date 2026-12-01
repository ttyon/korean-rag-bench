#!/bin/zsh
# Pre-fetch embedding models into the HF cache (resumable). Run in tmux.
cd "$(dirname "$0")/.."
for m in BAAI/bge-m3 Qwen/Qwen3-Embedding-8B Qwen/Qwen3-VL-Embedding-8B; do
  echo "== $m"
  uv run hf download "$m" --exclude "onnx/*" --exclude "*.onnx" || echo "FAILED $m"
done
echo DONE
