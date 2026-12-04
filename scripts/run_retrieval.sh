#!/bin/zsh
# Full retrieval experiment matrix. Idempotent: embeddings are cached in data/index/.
#   ./scripts/run_retrieval.sh            # everything that does not need VLM transcription
#   VLM=1 ./scripts/run_retrieval.sh      # + runs on VLM-transcribed text (after scripts/run_vlm_parse.sh)
set -e
cd "$(dirname "$0")/.."
R() { uv run python -m krb.retrieve "$@"; }   # function: zsh does not word-split $VARS

# --- 1. document representations
uv run python -m krb.parse render
uv run python -m krb.parse text
uv run python -m krb.chunk --parser pymupdf --strategy page
uv run python -m krb.chunk --parser pymupdf --strategy recursive --size 500 --overlap 100
uv run python -m krb.chunk --parser image
[[ -n "$VLM" ]] && uv run python -m krb.chunk --parser vlm --strategy page

# --- 2. text retrievers on the PDF text layer (Korean-aware sparse vs dense)
R bm25 --chunks pymupdf__page --tokenizer whitespace
R bm25 --chunks pymupdf__page --tokenizer kiwi
R bm25 --chunks pymupdf__recursive500-100 --tokenizer kiwi
R dense --chunks pymupdf__page --model bge-m3
R dense --chunks pymupdf__recursive500-100 --model bge-m3
R dense --chunks pymupdf__page --model qwen3-emb-8b --batch 4

# --- 3. multimodal embedding: same model & query encoder, document side varies
for m in qwen3-vl-emb-2b qwen3-vl-emb-8b; do
  R dense --chunks pymupdf__page --model $m --doc-input text --batch 8
  R dense --chunks pymupdf__page --model $m --doc-input image --batch 2
  R dense --chunks pymupdf__page --model $m --doc-input text+image --batch 2
done

# --- 4. VLM-transcribed text (page image -> text by Qwen3.8-27B)
if [[ -n "$VLM" ]]; then
  R bm25 --chunks vlm__page --tokenizer kiwi
  R dense --chunks vlm__page --model qwen3-emb-8b --batch 4
  R dense --chunks vlm__page --model qwen3-vl-emb-8b --doc-input text --batch 8  # same model as image run
fi

# --- 5. hybrids (page-level fusion)
R fuse --method rrf --runs bm25-kiwi__pymupdf__page qwen3-emb-8b-text__pymupdf__page
R fuse --method rrf --runs bm25-kiwi__pymupdf__page qwen3-vl-emb-8b-image__pymupdf__page
# RRF rewards pages found by both lists -> loses image-only hits; score fusion keeps them
for w in 1 2 3; do
  R fuse --method minmax --runs bm25-kiwi__pymupdf__page qwen3-vl-emb-8b-image__pymupdf__page --weights 1 $w
done
if [[ -n "$VLM" ]]; then
  R fuse --method rrf --runs bm25-kiwi__vlm__page qwen3-emb-8b-text__vlm__page
  R fuse --method minmax --runs bm25-kiwi__vlm__page qwen3-vl-emb-8b-image__pymupdf__page --weights 1 2
fi

uv run python -m krb.evaluate
uv run python -m krb.evaluate --by context_type
uv run python -m krb.evaluate --by domain
