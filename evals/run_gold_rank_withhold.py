"""Withhold rate of verbatim-answerable EIP questions by position of the gold document.

    python3 evals/run_gold_rank_withhold.py --seed 7 --out results/1212-gold-rank-withhold.json

Positions: first (gold-document chunks before the others) and last (after). Population:
answerable questions (train+test) whose offline extractive answer from the unmodified context
contains the reference value and whose context holds gold and other chunks. Offline.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ethrag.evalkit import load_questions, split_questions
from ethrag.ingest import load_corpus
from ethrag.pipeline import RagPipeline, extractive_answer
from ethrag.retrieval import HybridIndex
from ethrag.verify import claim_tokens, content_words, verify_answer
from ethrag.verifyeval import wilson

MIN_RELEVANCE = 0.4


def answers_question(q: dict, answer_text: str) -> bool:
    ref = q.get("answer", "")
    tokens = claim_tokens(ref)
    if tokens:
        return tokens <= claim_tokens(answer_text)
    words = content_words(ref)
    return bool(words) and len(words & content_words(answer_text)) / len(words) >= 0.7


def rate(k: int, n: int) -> dict:
    _p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "wilson_lo": lo, "wilson_hi": hi}


MIN_USABLE = 100
POSITIONS = ("first", "last")


def reorder(pos: str, ctx: list, gold_doc: str) -> list:
    gold = [c for c in ctx if c.doc == gold_doc]
    other = [c for c in ctx if c.doc != gold_doc]
    return gold + other if pos == "first" else other + gold


def summarize(rows: dict[str, list[tuple[bool, bool]]]) -> dict:
    """rows[pos]: (withheld, released_wrong) per usable question."""
    out = {}
    for pos in POSITIONS:
        v = rows[pos]
        w = rate(sum(x[0] for x in v), len(v))
        out[pos] = {"withhold_rate": w["rate"], "withhold": w,
                    "released_wrong": rate(sum(x[1] for x in v), len(v))}
    n = len(rows[POSITIONS[0]])
    diff = None if not n else out["last"]["withhold_rate"] - out["first"]["withhold_rate"]
    return {**out, "rate_difference_last_minus_first": diff, "n_usable": n,
            "enough_usable": n >= MIN_USABLE}


def run(data: str, questions: str, seed: int) -> dict:
    random.seed(seed)
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    index = HybridIndex(chunks)
    p = RagPipeline(chunks, index=index, min_relevance=MIN_RELEVANCE)
    rows: dict[str, list[tuple[bool, bool]]] = {c: [] for c in POSITIONS}
    for q in (x for x in train + test if x.get("answer")):
        ctx = p.retrieve(q["q"])
        gold_doc = q.get("gold_doc", "")
        if not ctx or not any(c.doc == gold_doc for c in ctx) \
                or all(c.doc == gold_doc for c in ctx):
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not answers_question(q, raw):
            continue
        for pos in POSITIONS:
            cctx = reorder(pos, ctx, gold_doc)
            draft = extractive_answer(q["q"], cctx)
            if draft == "INSUFFICIENT_CONTEXT":
                rows[pos].append((True, False))
                continue
            v = verify_answer(draft, {c.id: c for c in cctx}, [c.id for c in cctx], question=q["q"],
                              min_coverage=p.min_coverage, min_relevance=p.min_relevance,
                              min_novelty=p.min_novelty, check_negation=p.check_negation)
            rows[pos].append((not v.ok, v.ok and not answers_question(q, draft)))
    return {"split": "train+test", "min_relevance": MIN_RELEVANCE, "by_rank": summarize(rows)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--questions", default=str(ROOT / "evals" / "questions.jsonl"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.time()
    res = run(a.data, a.questions, a.seed)
    res["provenance"] = {
        "started_at": started, "seeds": [a.seed],
        "command": "python3 evals/run_gold_rank_withhold.py "
                   + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, "
                    f"python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["by_rank"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
