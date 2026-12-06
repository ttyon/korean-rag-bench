#!/usr/bin/env zsh
# E2E: generate answers with local Qwen3.8-27B, then grade with Claude (krb.judge).
# Needs: llm-server (mlx-vlm, 127.0.0.1:8080) running, retrieval runs in results/runs/.
# VLM=1 adds the runs that use VLM-transcribed page text (needs data/parsed/vlm complete).
set -e
cd "$(dirname "$0")/.."
G() { uv run python -m krb.generate "$@"; }
J() { uv run python -m krb.judge grade --answers "$1"; }

BEST='fuse-minmax-w1:2[bm25-kiwi__pymupdf__page+qwen3-vl-emb-8b-image__pymupdf__page]'

# --- oracle: gold page given directly -> upper bound of each representation
G --oracle --context image                         && J oracle__image
G --oracle --context text --text-source pymupdf    && J oracle__text-pymupdf
# --- retrieval -> generation
G --run "$BEST" --context text --text-source pymupdf --k 5 && J "${BEST}__gen-text-pymupdf-k5"
G --run "$BEST" --context image --k 3                      && J "${BEST}__gen-image-k3"

# --- image + text together: does the text layer fix the VLM's misreadings of dense pages?
G --oracle --context text+image --text-source pymupdf             && J oracle__text+image-pymupdf
G --run "$BEST" --context text+image --text-source pymupdf --k 3  && J "${BEST}__gen-text+image-pymupdf-k3"

if [[ -n "$VLM" ]]; then
  G --oracle --context text --text-source vlm               && J oracle__text-vlm
  G --run "$BEST" --context text --text-source vlm --k 5    && J "${BEST}__gen-text-vlm-k5"
  # full multimodal pipeline: retriever on VLM text + page images, generator on VLM text (+ images)
  BV='fuse-minmax-w1:2[bm25-kiwi__vlm__page+qwen3-vl-emb-8b-image__pymupdf__page]'
  G --run "$BV" --context text --text-source vlm --k 5         && J "${BV}__gen-text-vlm-k5"
  G --run "$BV" --context text+image --text-source vlm --k 3   && J "${BV}__gen-text+image-vlm-k3"
fi
uv run python -m krb.judge summary
