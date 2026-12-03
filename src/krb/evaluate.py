"""Retrieval evaluation.

    uv run python -m krb.evaluate                 # all runs in results/runs
    uv run python -m krb.evaluate --runs A B --by context_type

Each question has exactly one relevant file and one relevant page. A run ranks chunks; we derive
  - file ranking : chunk ranking with duplicate files removed (first occurrence order)
  - page ranking : chunk ranking with duplicate (file, page) removed
and compute standard single-relevant-item metrics on each: Hit@k (=Recall@k), MRR@10, nDCG@10.

Dedup matters: without it, 5 chunks from the right file count as 5 hits, and a ranking that puts
one right chunk first and then 4 other files' chunks is scored *worse*.

Question filters:
  - file level : questions whose target file was collected
  - page level : additionally page known and file's page count matches the benchmark's
"""

from __future__ import annotations

import argparse
import math

import pandas as pd

from krb.common import RUNS_DIR, available_doc_ids, load_run, meta_of_run, questions
from krb.paths import DATA, RESULTS
from krb.retrieve import chunk_page

KS = (1, 3, 5, 10)


def dedup(seq):
    seen = set()
    return [x for x in seq if not (x in seen or seen.add(x))]


def rank_of(ranking: list, target) -> int | None:
    try:
        return ranking.index(target) + 1
    except ValueError:
        return None


def page_eval_ok() -> set[str]:
    """docs whose page numbering can be trusted: page count matches documents.csv, or the
    offset was verified by hand (krb.prepare.PAGE_FIXES)."""
    from krb.prepare import PAGE_FIXES

    m = DATA / "manifest.csv"
    if not m.exists():
        return set(available_doc_ids())
    m = pd.read_csv(m)
    return set(m[m.status == "ok"].doc_id) | (set(PAGE_FIXES) & set(available_doc_ids()))


def per_question(run_name: str) -> pd.DataFrame:
    run = load_run(run_name)
    q = questions()
    avail, page_ok = set(available_doc_ids()), page_eval_ok()
    rows = []
    for r in q.itertuples():
        if r.doc_id not in avail or r.qid not in run:
            continue
        chunks = [chunk_page(cid) for cid, _ in run[r.qid]]
        files = dedup(d for d, _ in chunks)
        pages = dedup(chunks)
        page_eligible = r.doc_id in page_ok and not pd.isna(r.page_eval)
        row = {"qid": r.qid, "domain": r.domain, "context_type": r.context_type,
               "file_rank": rank_of(files, r.doc_id),
               "page_rank": rank_of(pages, (r.doc_id, int(r.page_eval))) if page_eligible else None,
               "page_eligible": page_eligible}
        rows.append(row)
    cols = ["qid", "domain", "context_type", "file_rank", "page_rank", "page_eligible"]
    return pd.DataFrame(rows, columns=cols)


def summarize(df: pd.DataFrame) -> dict:
    out = {"n_file": len(df), "n_page": int(df.page_eligible.sum())}
    for level in ("file", "page"):
        ranks = df[f"{level}_rank"] if level == "file" else df.loc[df.page_eligible, "page_rank"]
        n = len(ranks)
        if n == 0:
            continue
        r = ranks.fillna(10**9)
        for k in KS:
            out[f"{level}_hit@{k}"] = float((r <= k).mean())
        out[f"{level}_mrr@10"] = float(r.map(lambda x: 1 / x if x <= 10 else 0).mean())
        out[f"{level}_ndcg@10"] = float(r.map(lambda x: 1 / math.log2(x + 1) if x <= 10 else 0).mean())
    return out


def evaluate(run_names: list[str], by: str | None) -> pd.DataFrame:
    rows = []
    for name in run_names:
        df = per_question(name)
        (RESULTS / "per_question").mkdir(parents=True, exist_ok=True)
        df.to_csv(RESULTS / "per_question" / f"{name}.csv", index=False)
        meta = meta_of_run(name)
        groups = [("all", df)] + ([(g, sub) for g, sub in df.groupby(by)] if by else [])
        for g, sub in groups:
            rows.append({"run": name, "modality": meta.get("modality", ""), "group": g, **summarize(sub)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--by", choices=["domain", "context_type"], help="also break down by")
    ap.add_argument("--cols", default="file_hit@1,file_hit@5,file_mrr@10,page_hit@1,page_hit@5,page_mrr@10,page_ndcg@10")
    a = ap.parse_args()
    names = a.runs or sorted(p.name.removesuffix(".jsonl") for p in RUNS_DIR.glob("*.jsonl"))
    res = evaluate(names, a.by)
    out = RESULTS / ("retrieval_summary.csv" if not a.by else f"retrieval_by_{a.by}.csv")
    res.to_csv(out, index=False)
    cols = ["run", "group", "n_file", "n_page"] + a.cols.split(",")
    with pd.option_context("display.max_rows", 500, "display.width", 250, "display.max_colwidth", 70):
        print(res[cols].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
