"""Answer generation with the local VLM (Qwen3.8-27B via mlx-vlm server).

    uv run python -m krb.generate --run <retrieval run> --context text  --text-source pymupdf --k 5
    uv run python -m krb.generate --run <retrieval run> --context image --k 3
    uv run python -m krb.generate --run <retrieval run> --context text+image --text-source vlm --k 3
    uv run python -m krb.generate --oracle --context image --k 1   # upper bound: gold page given

Context unit = page (the run is collapsed to a page ranking), so text and image contexts are
the same pages and differ only in how they are shown to the model.
Output: results/answers/{name}.jsonl  (resumable: existing qids are skipped)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import re
import time

import pandas as pd
from PIL import Image

from krb.common import available_doc_ids, load_run, read_jsonl, questions, write_jsonl
from krb.evaluate import page_eval_ok
from krb.llm import local_client
from krb.paths import PAGES_DIR, PARSED_DIR, RESULTS
from krb.retrieve import chunk_page, to_pages

SYSTEM = (
    "당신은 문서 기반 질의응답 어시스턴트입니다. 제공된 문서 페이지만 근거로 질문에 한국어로 답하세요. "
    "표나 그림의 수치가 필요하면 정확히 인용하세요. 문서에서 답을 찾을 수 없으면 "
    "'문서에서 답을 찾을 수 없습니다'라고 답하세요. 답변은 핵심 위주로 간결하게 작성하세요."
)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
ANSWERS_DIR = RESULTS / "answers"


def page_text(source: str, doc: str, page: int, cache: dict) -> str:
    if (source, doc) not in cache:
        path = PARSED_DIR / source / f"{doc}.jsonl"
        cache[(source, doc)] = {r["page"]: r["text"] for r in read_jsonl(path)} if path.exists() else {}
    return cache[(source, doc)].get(page, "")


def image_b64(doc: str, page: int, max_side: int) -> str:
    img = Image.open(PAGES_DIR / doc / f"{page:03d}.png").convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def build_messages(question: str, pages: list[tuple[str, int]], context: str, text_source: str,
                   max_side: int, cache: dict) -> list[dict]:
    content: list[dict] = []
    for i, (doc, page) in enumerate(pages, start=1):
        content.append({"type": "text", "text": f"[문서 {i}] ({doc}, {page}페이지)"})
        if "image" in context:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64(doc, page, max_side)}"}})
        if "text" in context:
            content.append({"type": "text", "text": page_text(text_source, doc, page, cache) or "(텍스트 없음)"})
    content.append({"type": "text", "text": f"질문: {question}"})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


async def answer_one(client, model, messages, sem, max_tokens) -> tuple[str, float]:
    async with sem:
        t0 = time.time()
        resp = await client.chat.completions.create(model=model, messages=messages,
                                                    max_tokens=max_tokens, temperature=0.0)
    text = THINK_RE.sub("", resp.choices[0].message.content or "").strip()
    return text, time.time() - t0


async def generate(a) -> None:
    q = questions()
    q = q[q.doc_id.isin(available_doc_ids())]  # only questions whose source PDF we have (265)
    if a.oracle:
        ok = page_eval_ok()
        page_lists = {r.qid: [(r.doc_id, int(r.page_eval))] for r in q.itertuples()
                      if not _isna(r.page_eval) and r.doc_id in ok}
        name = f"oracle__{a.context}" + (f"-{a.text_source}" if "text" in a.context else "")
    else:
        run = load_run(a.run)
        page_lists = {qid: [chunk_page(pid) for pid, _ in to_pages(hits)[: a.k]] for qid, hits in run.items()
                      if qid in set(q.qid)}
        name = f"{a.run}__gen-{a.context}" + (f"-{a.text_source}" if "text" in a.context else "") + f"-k{a.k}"
    if a.qids:
        page_lists = {k: v for k, v in page_lists.items() if k in set(a.qids)}

    out = ANSWERS_DIR / f"{name}.jsonl"
    done = {r["qid"]: r for r in read_jsonl(out)} if out.exists() else {}
    todo = [r for r in q.itertuples() if r.qid in page_lists and r.qid not in done]
    print(f"{name}: {len(done)} done, {len(todo)} to go")

    client, model = local_client(async_=True)
    sem = asyncio.Semaphore(a.concurrency)
    cache: dict = {}
    batch = 10  # flush every N answers -> resumable
    for s in range(0, len(todo), batch):
        rows = todo[s:s + batch]
        msgs = [build_messages(r.question, page_lists[r.qid], a.context, a.text_source, a.max_side, cache)
                for r in rows]
        results = await asyncio.gather(*[answer_one(client, model, m, sem, a.max_tokens) for m in msgs])
        for r, (text, sec) in zip(rows, results):
            done[r.qid] = {"qid": r.qid, "answer": text, "pages": [list(p) for p in page_lists[r.qid]],
                           "seconds": round(sec, 1)}
        write_jsonl(out, [done[k] for k in sorted(done)])
        print(f"  {len(done)}/{len(page_lists)}  last batch avg {sum(x[1] for x in results)/len(results):.1f}s/q",
              flush=True)
    print(f"-> {out}")


def _isna(x) -> bool:
    return x is None or pd.isna(x)  # pd.NA: `x != x` is NA and bool(NA) raises, so test via pandas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="retrieval run name")
    ap.add_argument("--oracle", action="store_true", help="give the gold page instead of retrieved pages")
    ap.add_argument("--context", default="text", choices=["text", "image", "text+image"])
    ap.add_argument("--text-source", default="pymupdf", help="parsed/{source} used for text context")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=1400, help="image long side in px")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--qids", nargs="*")
    a = ap.parse_args()
    assert a.run or a.oracle
    asyncio.run(generate(a))


if __name__ == "__main__":
    main()
