"""Shared data access: documents, questions, chunks, runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from krb.paths import DATA, PDF_DIR, RESULTS

CHUNKS_DIR = DATA / "chunks"
RUNS_DIR = RESULTS / "runs"


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def documents() -> pd.DataFrame:
    return pd.read_csv(DATA / "documents.csv")


def questions() -> pd.DataFrame:
    q = pd.read_csv(DATA / "questions.csv")
    q["page"] = q["page"].astype("Int64")
    q["page_eval"] = q["page_eval"].astype("Int64")
    return q


def available_doc_ids() -> list[str]:
    """Docs usable for the benchmark: manifest status ok/page_mismatch if a manifest exists,
    otherwise whatever PDFs are present."""
    manifest = DATA / "manifest.csv"
    if manifest.exists():
        m = pd.read_csv(manifest)
        ids = m[m.status.isin(["ok", "page_mismatch"])].doc_id.tolist()
    else:
        ids = [p.stem for p in PDF_DIR.glob("*.pdf")]
    return sorted(i for i in ids if (PDF_DIR / f"{i}.pdf").exists())


def load_chunks(name: str) -> list[dict]:
    """A chunk: {chunk_id, doc_id, pages: [int], text?, image?}"""
    return list(read_jsonl(CHUNKS_DIR / f"{name}.jsonl"))


def save_run(name: str, run: dict[str, list[tuple[str, float]]], meta: dict | None = None) -> Path:
    """run: qid -> ranked [(chunk_id, score)]."""
    path = RUNS_DIR / f"{name}.jsonl"
    rows = ({"qid": q, "hits": [[c, round(float(s), 6)] for c, s in hits]} for q, hits in run.items())
    write_jsonl(path, rows)
    if meta is not None:
        (RUNS_DIR / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return path


def load_run(name: str) -> dict[str, list[tuple[str, float]]]:
    return {r["qid"]: [tuple(h) for h in r["hits"]] for r in read_jsonl(RUNS_DIR / f"{name}.jsonl")}


def meta_of_run(name: str) -> dict:
    p = RUNS_DIR / f"{name}.meta.json"
    return json.loads(p.read_text()) if p.exists() else {}
