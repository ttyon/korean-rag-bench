"""LLM-as-judge with Claude: grade generated answers against the reference answer.

    uv run python -m krb.judge calibrate --n 400          # agreement with allganize's O/X labels
    uv run python -m krb.judge grade --answers <answers file stem>
    uv run python -m krb.judge summary                    # accuracy table for all graded files

Rubric follows allganize's setup: answer correctness scored 1-5, "O" if score >= 4.
(allganize voted 4 LLM evaluators; we use one stronger judge and validate it against their labels.)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

import pandas as pd

from krb.common import read_jsonl, questions, write_jsonl
from krb.paths import RAW, RESULTS

JUDGE_MODEL = os.environ.get("KRB_JUDGE_MODEL", "claude-opus-5-5")
JUDGE_EFFORT = os.environ.get("KRB_JUDGE_EFFORT", "low")
PASS_SCORE = 4
JUDGED_DIR = RESULTS / "judged"

RUBRIC = """You grade answers from a Korean document question-answering system.
Compare the candidate answer with the reference answer and score its correctness from 1 to 5.

5: Fully correct. Contains the key facts/numbers of the reference; no contradictions.
4: Correct on the key points; minor omissions or extra detail that does not contradict the reference.
3: Partially correct; misses an important part of the reference or contains a notable error.
2: Mostly incorrect; only marginal overlap with the reference.
1: Incorrect, contradicts the reference, or declines to answer (e.g. "cannot find in the document").

Rules:
- The reference answer is ground truth. Judge factual agreement, not style, length or language polish.
- Numbers, dates, units and named entities must match the reference to count as correct.
- Extra information is fine unless it contradicts the reference.
- Write the reason in one short Korean sentence."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    },
    "required": ["reason", "score"],
    "additionalProperties": False,
}


def client():
    import anthropic

    key = os.environ.get("ANTHROPIC_API_KEY")
    key_file = Path("~/.config/anthropic/api_key").expanduser()
    if not key and key_file.exists():
        key = key_file.read_text().strip()
    return anthropic.AsyncAnthropic(api_key=key, max_retries=4)


async def judge_one(c, sem, question: str, reference: str, candidate: str) -> dict:
    prompt = (f"<question>\n{question}\n</question>\n<reference_answer>\n{reference}\n</reference_answer>\n"
              f"<candidate_answer>\n{candidate or '(빈 답변)'}\n</candidate_answer>")
    async with sem:
        resp = await c.beta.messages.create(
            model=JUDGE_MODEL,
            max_tokens=2048,
            system=RUBRIC,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": JUDGE_EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    if resp.stop_reason == "refusal":
        return {"score": None, "verdict": None, "reason": "refusal", "judge_model": resp.model}
    data = json.loads(next(b.text for b in resp.content if b.type == "text"))
    return {"score": data["score"], "verdict": "O" if data["score"] >= PASS_SCORE else "X",
            "reason": data["reason"], "judge_model": resp.model,
            "in_tok": resp.usage.input_tokens, "out_tok": resp.usage.output_tokens}


async def judge_many(items: list[dict], out: Path, concurrency: int) -> list[dict]:
    """items: {key, question, reference, candidate, ...}; resumable by key."""
    done = {r["key"]: r for r in read_jsonl(out)} if out.exists() else {}
    todo = [it for it in items if it["key"] not in done]
    print(f"{out.stem}: {len(done)} judged, {len(todo)} to go (judge={JUDGE_MODEL}, effort={JUDGE_EFFORT})")
    c, sem = client(), asyncio.Semaphore(concurrency)
    for s in range(0, len(todo), 50):
        part = todo[s:s + 50]
        res = await asyncio.gather(*[judge_one(c, sem, it["question"], it["reference"], it["candidate"])
                                     for it in part])
        for it, r in zip(part, res):
            done[it["key"]] = {**{k: v for k, v in it.items() if k not in ("reference",)}, **r}
        write_jsonl(out, list(done.values()))
        print(f"  {len(done)}/{len(items)}", flush=True)
    return list(done.values())


# ------------------------------------------------------------------ calibration
def calibrate(n: int, seed: int, concurrency: int) -> None:
    raw = pd.read_csv(RAW / "rag_evaluation_result.csv")
    q = questions()
    systems = sorted(c.removesuffix("_ox") for c in raw.columns if c.endswith("_ox"))
    rows = []
    for i, r in raw.iterrows():
        for s in systems:
            ox, ans = r.get(f"{s}_ox"), r.get(f"{s}_answer")
            if ox in ("O", "X") and isinstance(ans, str) and ans.strip():
                rows.append({"key": f"{q.qid[i]}|{s}", "qid": q.qid[i], "system": s, "label": ox,
                             "domain": r.domain, "question": q.question[i], "reference": q.answer[i],
                             "candidate": ans.strip()})
    pool = pd.DataFrame(rows)
    # balanced sample so kappa is not dominated by the majority class
    per = n // 2
    sample = pd.concat([g.sample(min(per, len(g)), random_state=seed) for _, g in pool.groupby("label")])
    out = JUDGED_DIR / "calibration.jsonl"
    res = pd.DataFrame(asyncio.run(judge_many(sample.to_dict("records"), out, concurrency)))
    res = res[res.verdict.notna()]
    report_agreement(res)


def report_agreement(res: pd.DataFrame) -> None:
    y, p = (res.label == "O"), (res.verdict == "O")
    acc = (y == p).mean()
    po, pe = acc, y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean())
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    tp, fp = (y & p).sum(), (~y & p).sum()
    fn, tn = (y & ~p).sum(), (~y & ~p).sum()
    print(f"n={len(res)}  agreement={acc:.3f}  cohen_kappa={kappa:.3f}")
    print(f"confusion (rows=allganize label, cols=our judge):\n           O     X\n  O  {tp:6d}{fn:6d}\n  X  {fp:6d}{tn:6d}")
    summary = {"n": int(len(res)), "agreement": float(acc), "kappa": float(kappa),
               "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
               "judge_model": JUDGE_MODEL, "effort": JUDGE_EFFORT}
    (JUDGED_DIR / "calibration_summary.json").write_text(json.dumps(summary, indent=2))


# ------------------------------------------------------------------ grading our answers
def grade(answers: str, concurrency: int) -> None:
    q = questions().set_index("qid")
    ans = list(read_jsonl(RESULTS / "answers" / f"{answers}.jsonl"))
    items = [{"key": a["qid"], "qid": a["qid"], "domain": q.domain[a["qid"]],
              "context_type": q.context_type[a["qid"]], "question": q.question[a["qid"]],
              "reference": q.answer[a["qid"]], "candidate": a["answer"]} for a in ans]
    res = pd.DataFrame(asyncio.run(judge_many(items, JUDGED_DIR / f"{answers}.jsonl", concurrency)))
    print(f"accuracy: {(res.verdict == 'O').mean():.3f} ({(res.verdict == 'O').sum()}/{len(res)})")


def summary() -> None:
    rows = []
    for p in sorted(JUDGED_DIR.glob("*.jsonl")):
        if p.stem == "calibration":
            continue
        df = pd.DataFrame(read_jsonl(p))
        df["ok"] = df.verdict == "O"
        row = {"answers": p.stem, "n": len(df), "acc": df.ok.mean()}
        row.update({f"{d}": g.ok.mean() for d, g in df.groupby("domain")})
        row.update({f"ctx:{c}": g.ok.mean() for c, g in df.groupby("context_type")})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "e2e_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(out.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--n", type=int, default=400)
    c.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("grade")
    g.add_argument("--answers", required=True)
    sub.add_parser("summary")
    for p in (c, g):
        p.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    JUDGED_DIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "calibrate":
        calibrate(a.n, a.seed, a.concurrency)
    elif a.cmd == "grade":
        grade(a.answers, a.concurrency)
    else:
        summary()


if __name__ == "__main__":
    main()
