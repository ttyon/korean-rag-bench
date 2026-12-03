"""Chunking: per-page parser output -> retrieval units.

    uv run python -m krb.chunk --parser pymupdf --strategy page
    uv run python -m krb.chunk --parser pymupdf --strategy recursive --size 500 --overlap 100
    uv run python -m krb.chunk --parser image                     # one unit per page image

Chunks never cross page boundaries, so every chunk maps to exactly one (doc_id, page).
That keeps page-level evaluation exact and makes text and image indexes directly comparable.
Output: data/chunks/{name}.jsonl with {chunk_id, doc_id, pages, text | image}.
"""

from __future__ import annotations

import argparse
import re

from krb.common import CHUNKS_DIR, available_doc_ids, documents, read_jsonl, write_jsonl
from krb.paths import PAGES_DIR, PARSED_DIR

SEPARATORS = ["\n\n", "\n", ". ", "다. ", " ", ""]


def recursive_split(text: str, size: int, overlap: int, seps=SEPARATORS) -> list[str]:
    """LangChain-style recursive character splitter (the allganize LangChain baseline's chunking),
    implemented inline to avoid the dependency."""
    if len(text) <= size:
        return [text] if text.strip() else []
    sep = next((s for s in seps if s and s in text), "")
    parts = text.split(sep) if sep else list(text)
    rest = seps[seps.index(sep) + 1:] if sep in seps else [""]

    chunks, cur = [], ""
    for part in parts:
        piece = part + sep if sep else part
        if len(piece) > size:  # too big even alone -> recurse with finer separators
            if cur.strip():
                chunks.append(cur)
            chunks.extend(recursive_split(piece, size, overlap, rest))
            cur = ""
            continue
        if len(cur) + len(piece) > size and cur.strip():
            chunks.append(cur)
            cur = cur[-overlap:] if overlap else ""
        cur += piece
    if cur.strip():
        chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


def clean(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_text_chunks(parser: str, strategy: str, size: int, overlap: int, title: bool):
    titles = dict(zip(documents().doc_id, documents().file_name.str.replace(r"\.pdf$", "", regex=True)))
    for doc_id in available_doc_ids():
        path = PARSED_DIR / parser / f"{doc_id}.jsonl"
        if not path.exists():
            continue
        for row in read_jsonl(path):
            text = clean(row["text"])
            pieces = [text] if strategy == "page" else recursive_split(text, size, overlap)
            if not pieces:  # keep empty pages addressable (scanned / image-only pages)
                pieces = [""]
            for j, piece in enumerate(pieces):
                if title:  # contextual header: file name often carries the topic/date
                    piece = f"[{titles[doc_id]}]\n{piece}"
                yield {"chunk_id": f"{doc_id}#p{row['page']}#c{j}", "doc_id": doc_id,
                       "pages": [row["page"]], "text": piece}


def build_image_chunks():
    for doc_id in available_doc_ids():
        for img in sorted((PAGES_DIR / doc_id).glob("*.png")):
            page = int(img.stem)
            yield {"chunk_id": f"{doc_id}#p{page}#img", "doc_id": doc_id, "pages": [page],
                   "image": str(img.relative_to(PAGES_DIR))}


def chunkset_name(parser: str, strategy: str, size: int, overlap: int, title: bool) -> str:
    if parser == "image":
        return "image__page"
    name = f"{parser}__{strategy}" + (f"{size}-{overlap}" if strategy == "recursive" else "")
    return name + ("__title" if title else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", default="pymupdf", help="pymupdf | vlm | image")
    ap.add_argument("--strategy", default="page", choices=["page", "recursive"])
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=100)
    ap.add_argument("--title", action="store_true", help="prefix each chunk with the file name")
    a = ap.parse_args()

    name = chunkset_name(a.parser, a.strategy, a.size, a.overlap, a.title)
    rows = build_image_chunks() if a.parser == "image" else build_text_chunks(
        a.parser, a.strategy, a.size, a.overlap, a.title)
    n = write_jsonl(CHUNKS_DIR / f"{name}.jsonl", rows)
    print(f"{name}: {n} chunks")


if __name__ == "__main__":
    main()
