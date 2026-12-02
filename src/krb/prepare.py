"""Normalize the raw allganize CSVs into data/documents.csv and data/questions.csv.

    uv run python -m krb.prepare

- doc_id: "{domain}-{nn}" (file names contain ★, +, [], spaces... so we never key on them)
- context_type: medical uses "text" for what other domains call "paragraph" -> unified to "paragraph"
- Known dataset issues (fixed/flagged here):
  * Q75 targets "(보도자료)2024년+교육부+주요정책+추진계획+발표_업무계획.pdf", which is not in documents.csv.
    It is another attachment of the same MOE post -> added as an extra document (official=False).
  * Q184 has an empty target_page_no -> page=None (used for file-level metrics only).
- Page fixes for collected files whose edition differs from the benchmark's (see PAGE_FIXES):
  `page` keeps the benchmark value, `page_eval` is the page number in *our* copy.
"""

import pandas as pd

from krb.paths import DATA, RAW

EXTRA_DOCS = [
    {
        "domain": "public",
        "file_name": "(보도자료)2024년+교육부+주요정책+추진계획+발표_업무계획.pdf",
        "same_post_as": "(보도자료)2024년+교육부+주요정책+추진계획+발표_보도자료.pdf",
    }
]


# Verified by matching each question's answer text against every page of our copy
# (kiwi noun overlap; all questions of the doc agree on the offset).
PAGE_FIXES = {
    "public-08": -1,   # MOFA only serves a revised 47p edition (benchmark: 48p); gt page p -> p-1 (13/13 q)
    "commerce-06": 0,  # 6p file vs 9p in documents.csv (Wayback copy identical); gt pages match (3/3 q)
}


def main() -> None:
    docs = pd.read_csv(RAW / "documents.csv")
    docs["official"] = True
    for extra in EXTRA_DOCS:
        src = docs[docs.file_name == extra["same_post_as"]].iloc[0]
        docs = pd.concat(
            [
                docs,
                pd.DataFrame(
                    [{"domain": extra["domain"], "file_name": extra["file_name"],
                      "pages": pd.NA, "url": src.url, "official": False}]
                ),
            ],
            ignore_index=True,
        )
    docs["doc_id"] = docs.groupby("domain", sort=False).cumcount().map("{:02d}".format)
    docs["doc_id"] = docs.domain + "-" + docs.doc_id
    docs = docs[["doc_id", "domain", "file_name", "pages", "url", "official"]]

    raw_q = pd.read_csv(RAW / "rag_evaluation_result.csv")
    name2id = dict(zip(docs.file_name, docs.doc_id))
    q = pd.DataFrame(
        {
            "qid": [f"q{i:03d}" for i in range(len(raw_q))],
            "domain": raw_q.domain,
            "question": raw_q.question.str.strip(),
            "answer": raw_q.target_answer.str.strip(),
            "doc_id": raw_q.target_file_name.map(name2id),
            "page": pd.to_numeric(raw_q.target_page_no.astype(str).str.strip(), errors="coerce").astype("Int64"),
            "context_type": raw_q.context_type.replace({"text": "paragraph"}),
        }
    )
    assert q.doc_id.notna().all(), q[q.doc_id.isna()]
    q["page_eval"] = (q.page + q.doc_id.map(PAGE_FIXES).fillna(0).astype(int)).astype("Int64")

    DATA.mkdir(exist_ok=True)
    docs.to_csv(DATA / "documents.csv", index=False)
    q.to_csv(DATA / "questions.csv", index=False)
    print(f"documents: {len(docs)} ({(~docs.official).sum()} extra)  questions: {len(q)}"
          f"  (no page: {q.page.isna().sum()})")
    print(q.groupby(["domain", "context_type"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
