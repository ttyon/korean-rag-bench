#!/bin/zsh
# Render pages + VLM transcription for all available PDFs (resumable; re-run after new PDFs arrive).
# Needs the local mlx-vlm server (tmux `llm-server`, ~/ttyon/llm-serving/scripts/serve.sh).
cd "$(dirname "$0")/.."
uv run python -m krb.parse render
uv run python -m krb.parse text
uv run python -m krb.parse vlm --concurrency 2
echo DONE
