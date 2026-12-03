"""Retrievers -> run files (results/runs/{name}.jsonl: qid -> top-100 [chunk_id, score]).

    # sparse (Korean morphological BM25 vs whitespace BM25)
    uv run python -m krb.retrieve bm25  --chunks pymupdf__page --tokenizer kiwi
    # dense text embedding
    uv run python -m krb.retrieve dense --chunks pymupdf__page --model qwen3-emb-4b
    # multimodal embedding: same model/query encoder, document side = text | image | text+image
    uv run python -m krb.retrieve dense --chunks pymupdf__page --model qwen3-vl-emb-2b --doc-input image
    # fusion at page level (works across modalities)
    uv run python -m krb.retrieve fuse --runs A B --method rrf

Every chunk_id encodes "{doc_id}#p{page}#...", so any run can be collapsed to pages.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections import Counter
from functools import lru_cache

import numpy as np

from krb.common import load_chunks, load_run, questions, save_run
from krb.paths import INDEX_DIR, PAGES_DIR

TOP_K = 100
CHUNK_RE = re.compile(r"^(?P<doc>.+)#p(?P<page>\d+)#")


def chunk_page(chunk_id: str) -> tuple[str, int]:
    m = CHUNK_RE.match(chunk_id)
    return m["doc"], int(m["page"])


def topk(scores: np.ndarray, ids: list[str], k: int = TOP_K) -> list[tuple[str, float]]:
    k = min(k, len(ids))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(ids[i], float(scores[i])) for i in idx]


# ------------------------------------------------------------------ BM25
@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


# content-bearing POS: nouns, numerals, foreign words, hanja, roots, verb/adjective stems, adverbs
KIWI_KEEP = ("NNG", "NNP", "NR", "SL", "SH", "SN", "XR", "VV", "VA", "MAG")


def tokenize(texts: list[str], how: str) -> list[list[str]]:
    if how == "whitespace":
        return [re.findall(r"\w+", t.lower()) for t in texts]
    kiwi = _kiwi()
    return [[t.form.lower() for t in toks if t.tag in KIWI_KEEP] for toks in kiwi.tokenize(texts)]


class BM25:
    """Okapi BM25 over a scipy CSR doc-term matrix with precomputed term weights."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.2, b: float = 0.75):
        from scipy.sparse import csr_matrix

        self.vocab = {t: i for i, t in enumerate(sorted({t for d in corpus for t in d}))}
        n = len(corpus)
        lens = np.array([len(d) for d in corpus], dtype=np.float32)
        avgdl = lens.mean() if n else 0.0
        df = Counter(t for d in corpus for t in set(d))
        idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        rows, cols, vals = [], [], []
        for i, d in enumerate(corpus):
            for t, tf in Counter(d).items():
                denom = tf + k1 * (1 - b + b * lens[i] / avgdl)
                rows.append(i)
                cols.append(self.vocab[t])
                vals.append(idf[t] * tf * (k1 + 1) / denom)
        self.matrix = csr_matrix((vals, (rows, cols)), shape=(n, len(self.vocab)), dtype=np.float32)

    def scores(self, query: list[str]) -> np.ndarray:
        cols = [self.vocab[t] for t in set(query) if t in self.vocab]
        if not cols:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        return np.asarray(self.matrix[:, cols].sum(axis=1)).ravel()


def run_bm25(chunks_name: str, tokenizer: str) -> None:
    chunks = load_chunks(chunks_name)
    q = questions()
    t0 = time.time()
    bm25 = BM25(tokenize([c["text"] for c in chunks], tokenizer))
    ids = [c["chunk_id"] for c in chunks]
    run = {qid: topk(bm25.scores(toks), ids)
           for qid, toks in zip(q.qid, tokenize(q.question.tolist(), tokenizer))}
    name = f"bm25-{tokenizer}__{chunks_name}"
    save_run(name, run, {"retriever": "bm25", "tokenizer": tokenizer, "chunks": chunks_name,
                         "modality": "text", "seconds": round(time.time() - t0, 1)})
    print(f"saved {name}")


# ------------------------------------------------------------------ dense / multimodal embeddings
QUERY_INSTRUCTION = "Given a question about Korean documents, retrieve the document page that answers it."

MODELS = {
    # text-only embedders
    "bge-m3": {"hf": "BAAI/bge-m3", "query": {}, "doc": {}, "modalities": {"text"}},
    "qwen3-emb-0.6b": {"hf": "Qwen/Qwen3-Embedding-0.6B",
                       "query": {"prompt": f"Instruct: {QUERY_INSTRUCTION}\nQuery:"}, "doc": {},
                       "modalities": {"text"}},
    "qwen3-emb-4b": {"hf": "Qwen/Qwen3-Embedding-4B",
                     "query": {"prompt": f"Instruct: {QUERY_INSTRUCTION}\nQuery:"}, "doc": {},
                     "modalities": {"text"}},
    "qwen3-emb-8b": {"hf": "Qwen/Qwen3-Embedding-8B",
                     "query": {"prompt": f"Instruct: {QUERY_INSTRUCTION}\nQuery:"}, "doc": {},
                     "modalities": {"text"}},
    # multimodal embedders (text / image / text+image share one space)
    "qwen3-vl-emb-2b": {"hf": "Qwen/Qwen3-VL-Embedding-2B", "query": {"prompt": QUERY_INSTRUCTION},
                        "doc": {}, "modalities": {"text", "image", "text+image"}},
    "qwen3-vl-emb-8b": {"hf": "Qwen/Qwen3-VL-Embedding-8B", "query": {"prompt": QUERY_INSTRUCTION},
                        "doc": {}, "modalities": {"text", "image", "text+image"}},
}


def load_model(key: str):
    import torch
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODELS[key]["hf"], device="mps", model_kwargs={"torch_dtype": torch.float16})


def doc_inputs(chunks: list[dict], doc_input: str):
    from PIL import Image

    for c in chunks:
        if doc_input == "text":
            yield c["text"]
            continue
        doc, page = chunk_page(c["chunk_id"])
        img = Image.open(PAGES_DIR / doc / f"{page:03d}.png").convert("RGB")
        yield {"image": img} if doc_input == "image" else {"text": c.get("text", ""), "image": img}


def encode_docs(model, key: str, chunks_name: str, chunks: list[dict], doc_input: str, batch: int):
    cache = INDEX_DIR / key / f"{chunks_name}__{doc_input}.npy"
    ids_file = cache.with_suffix(".ids.json")
    ids = [c["chunk_id"] for c in chunks]
    if cache.exists() and json.loads(ids_file.read_text()) == ids:
        return np.load(cache)
    from tqdm import tqdm

    embs = []
    gen = doc_inputs(chunks, doc_input)
    for start in tqdm(range(0, len(chunks), batch), desc=f"{key} docs ({doc_input})"):
        items = [next(gen) for _ in range(min(batch, len(chunks) - start))]
        embs.append(model.encode(items, normalize_embeddings=True, convert_to_numpy=True,
                                 **MODELS[key]["doc"]))
    emb = np.concatenate(embs).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb)
    ids_file.write_text(json.dumps(ids))
    return emb


def encode_queries(model, key: str, texts: list[str]) -> np.ndarray:
    cache = INDEX_DIR / key / "queries.npy"
    if cache.exists():
        emb = np.load(cache)
        if len(emb) == len(texts):
            return emb
    emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=16,
                       **MODELS[key]["query"]).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb)
    return emb


def run_dense(chunks_name: str, key: str, doc_input: str, batch: int) -> None:
    assert doc_input in MODELS[key]["modalities"], f"{key} does not take {doc_input}"
    chunks = load_chunks(chunks_name)
    q = questions()
    t0 = time.time()
    model = load_model(key)
    d = encode_docs(model, key, chunks_name, chunks, doc_input, batch)
    qe = encode_queries(model, key, q.question.tolist())
    del model
    gc.collect()
    sims = qe @ d.T  # cosine (both normalized); exact search, no ANN approximation in the comparison
    ids = [c["chunk_id"] for c in chunks]
    run = {qid: topk(sims[i], ids) for i, qid in enumerate(q.qid)}
    name = f"{key}-{doc_input}__{chunks_name}"
    save_run(name, run, {"retriever": "dense", "model": MODELS[key]["hf"], "chunks": chunks_name,
                         "modality": doc_input, "seconds": round(time.time() - t0, 1)})
    print(f"saved {name}")


# ------------------------------------------------------------------ fusion
def to_pages(hits: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Collapse a chunk ranking to a page ranking (max score per page, first-seen order)."""
    seen: dict[str, float] = {}
    for cid, s in hits:
        doc, page = chunk_page(cid)
        seen.setdefault(f"{doc}#p{page}#page", s)
    return list(seen.items())


def fuse(run_names: list[str], method: str, weights: list[float] | None, rrf_k: int = 60) -> None:
    runs = [load_run(n) for n in run_names]
    weights = weights or [1.0] * len(runs)
    fused = {}
    for qid in runs[0]:
        acc: Counter = Counter()
        for run, w in zip(runs, weights):
            pages = to_pages(run[qid])
            if method == "rrf":
                for rank, (pid, _) in enumerate(pages, start=1):
                    acc[pid] += w / (rrf_k + rank)
            else:  # min-max normalized score sum; pages missing from a run get 0 from it
                s = np.array([x[1] for x in pages])
                lo, hi = s.min(), s.max()
                for pid, v in pages:
                    acc[pid] += w * ((v - lo) / (hi - lo) if hi > lo else 1.0)
        fused[qid] = acc.most_common(TOP_K)
    tag = "+".join(run_names)  # full names keep 3+-way fusions distinct
    wtag = "" if len(set(weights)) == 1 else "-w" + ":".join(f"{w:g}" for w in weights)
    name = f"fuse-{method}{wtag}[{tag}]"
    save_run(name, fused, {"retriever": "fusion", "method": method, "runs": run_names,
                           "weights": weights, "modality": "fusion"})
    print(f"saved {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bm25")
    b.add_argument("--chunks", required=True)
    b.add_argument("--tokenizer", default="kiwi", choices=["kiwi", "whitespace"])
    d = sub.add_parser("dense")
    d.add_argument("--chunks", required=True)
    d.add_argument("--model", required=True, choices=list(MODELS))
    d.add_argument("--doc-input", default="text", choices=["text", "image", "text+image"])
    d.add_argument("--batch", type=int, default=8)
    f = sub.add_parser("fuse")
    f.add_argument("--runs", nargs="+", required=True)
    f.add_argument("--method", default="rrf", choices=["rrf", "minmax"])
    f.add_argument("--weights", nargs="*", type=float)
    a = ap.parse_args()
    if a.cmd == "bm25":
        run_bm25(a.chunks, a.tokenizer)
    elif a.cmd == "dense":
        run_dense(a.chunks, a.model, a.doc_input, a.batch)
    else:
        fuse(a.runs, a.method, a.weights)


if __name__ == "__main__":
    main()
