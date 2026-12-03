"""Document representation step: PDF -> per-page artifacts.

    uv run python -m krb.parse render            # page images  -> data/pages/{doc}/{page:03d}.png
    uv run python -m krb.parse text              # PyMuPDF text -> data/parsed/pymupdf/{doc}.jsonl
    uv run python -m krb.parse vlm [--limit N]   # VLM page transcription (local Qwen) -> data/parsed/vlm/{doc}.jsonl

Pages are 1-indexed to match the benchmark's target_page_no.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import time

import pymupdf
from tqdm import tqdm

from krb.common import available_doc_ids, read_jsonl, write_jsonl
from krb.paths import PAGES_DIR, PARSED_DIR, PDF_DIR

RENDER_DPI = 144  # A4 -> ~1190x1684 px: legible for the VLM, cheap enough to embed


def page_image_path(doc_id: str, page: int):
    return PAGES_DIR / doc_id / f"{page:03d}.png"


def render(doc_ids: list[str]) -> None:
    for doc_id in tqdm(doc_ids, desc="render"):
        with pymupdf.open(PDF_DIR / f"{doc_id}.pdf") as pdf:
            for i, page in enumerate(pdf, start=1):
                out = page_image_path(doc_id, i)
                if out.exists():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                page.get_pixmap(dpi=RENDER_DPI).save(out)


def extract_text(doc_ids: list[str]) -> None:
    """Baseline: the PDF's embedded text layer, in reading order (sort=True)."""
    empty = 0
    for doc_id in tqdm(doc_ids, desc="pymupdf"):
        rows = []
        with pymupdf.open(PDF_DIR / f"{doc_id}.pdf") as pdf:
            for i, page in enumerate(pdf, start=1):
                text = page.get_text("text", sort=True).strip()
                empty += not text
                rows.append({"doc_id": doc_id, "page": i, "text": text})
        write_jsonl(PARSED_DIR / "pymupdf" / f"{doc_id}.jsonl", rows)
    print(f"pages with no text layer: {empty}")


# ---------------------------------------------------------------- VLM transcription
VLM_PROMPT = """이 문서 페이지를 검색용 텍스트로 변환하세요.
- 본문 텍스트는 읽는 순서대로 그대로 옮기세요.
- 표는 마크다운 표로 옮기고, 셀 값과 단위를 빠짐없이 적으세요.
- 차트·그래프·도식·사진은 [그림: ...] 형식으로 제목, 축, 범례, 주요 수치와 추세를 구체적으로 설명하세요.
- 머리말/꼬리말/페이지 번호는 생략하세요.
- 페이지에 없는 내용은 추가하지 마세요. 변환 결과만 출력하세요."""


async def _transcribe(client, model: str, image_path, sem: asyncio.Semaphore, max_tokens: int) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode()
    async with sem:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": VLM_PROMPT},
            ]}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
    return resp.choices[0].message.content.strip()


async def _vlm(doc_ids: list[str], limit: int | None, concurrency: int, max_tokens: int) -> None:
    from krb.llm import local_client

    client, model = local_client(async_=True)
    sem = asyncio.Semaphore(concurrency)
    done_pages = 0
    for doc_id in doc_ids:
        out = PARSED_DIR / "vlm" / f"{doc_id}.jsonl"
        existing = {r["page"]: r for r in read_jsonl(out)} if out.exists() else {}
        pages = sorted(int(p.stem) for p in (PAGES_DIR / doc_id).glob("*.png"))
        todo = [p for p in pages if p not in existing]
        if not todo:
            continue
        t0 = time.time()
        # one doc at a time, flushed after each doc -> safe to kill/resume
        texts = await asyncio.gather(*[
            _transcribe(client, model, page_image_path(doc_id, p), sem, max_tokens) for p in todo
        ])
        for p, t in zip(todo, texts):
            existing[p] = {"doc_id": doc_id, "page": p, "text": t}
        write_jsonl(out, [existing[p] for p in sorted(existing)])
        done_pages += len(todo)
        print(f"[vlm] {doc_id}: {len(todo)} pages in {time.time() - t0:.0f}s", flush=True)
        if limit and done_pages >= limit:
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["render", "text", "vlm"])
    ap.add_argument("--docs", nargs="*", help="doc_ids (default: all available)")
    ap.add_argument("--limit", type=int, help="vlm: stop after ~N pages")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=2048)
    a = ap.parse_args()
    doc_ids = a.docs or available_doc_ids()
    print(f"{len(doc_ids)} docs")
    if a.step == "render":
        render(doc_ids)
    elif a.step == "text":
        extract_text(doc_ids)
    else:
        asyncio.run(_vlm(doc_ids, a.limit, a.concurrency, a.max_tokens))


if __name__ == "__main__":
    main()
