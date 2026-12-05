#!/usr/bin/env zsh
# After VLM transcription: retrieval on vlm__page, re-evaluate everything, then VLM-text generation.
set -e
cd "$(dirname "$0")/.."
R() { uv run python -m krb.retrieve "$@"; }
uv run python -m krb.chunk --parser vlm --strategy page
R bm25 --chunks vlm__page --tokenizer kiwi
R dense --chunks vlm__page --model qwen3-emb-8b --batch 4
R dense --chunks vlm__page --model qwen3-vl-emb-8b --doc-input text --batch 8
R fuse --method rrf --runs bm25-kiwi__vlm__page qwen3-emb-8b-text__vlm__page
R fuse --method minmax --runs bm25-kiwi__vlm__page qwen3-vl-emb-8b-image__pymupdf__page --weights 1 2
uv run python -m krb.evaluate
uv run python -m krb.evaluate --by context_type
uv run python -m krb.evaluate --by domain
VLM=1 ./scripts/run_generation.sh
