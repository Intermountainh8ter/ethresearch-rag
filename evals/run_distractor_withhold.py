"""Withhold rate of verbatim-answerable EIP questions by number of distractor chunks.

    python3 evals/run_distractor_withhold.py --seed 7 --out results/1213-distractor-withhold.json

Counts 0, 2, 4, 8 seeded random chunks from non-gold documents are appended after the
retrieved chunks (nested: the 2 are a prefix of the 4). Population: answerable questions
(train+test) whose offline extractive answer from the unmodified context contains the
reference value and whose context holds gold chunks. Offline.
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
COUNTS = (0, 2, 4, 8)


def add_distractors(ctx: list, sample: list, n: int) -> list:
    """Append the first n of a seeded sample (nested across n)."""
    return list(ctx) + sample[:n]


def slope(xs: list[float], ys: list[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) \
        / sum((x - mx) ** 2 for x in xs)


def summarize(rows: dict[int, list[tuple[bool, bool]]]) -> dict:
    """rows[count]: (withheld, released_wrong) per usable question."""
    out = {}
    for c in COUNTS:
        v = rows[c]
        w = rate(sum(x[0] for x in v), len(v))
        out[str(c)] = {"withhold_rate": w["rate"], "withhold": w,
                       "released_wrong": rate(sum(x[1] for x in v), len(v))}
    n = len(rows[COUNTS[0]])
    sl = None if not n else slope([float(c) for c in COUNTS],
                                  [out[str(c)]["withhold_rate"] for c in COUNTS])
    return {"counts": out, "slope_withhold_per_chunk": sl, "n_usable": n,
            "enough_usable": n >= MIN_USABLE}


def run(data: str, questions: str, seed: int) -> dict:
    random.seed(seed)
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    index = HybridIndex(chunks)
    p = RagPipeline(chunks, index=index, min_relevance=MIN_RELEVANCE)
    rows: dict[int, list[tuple[bool, bool]]] = {c: [] for c in COUNTS}
    for q in (x for x in train + test if x.get("answer")):
        ctx = p.retrieve(q["q"])
        gold_doc = q.get("gold_doc", "")
        if not ctx or not any(c.doc == gold_doc for c in ctx):
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not answers_question(q, raw):
            continue
        have = {c.id for c in ctx}
        pool = [c for c in chunks if c.doc != gold_doc and c.id not in have]
        sample = random.Random(f"{seed}:{q['q']}").sample(pool, min(max(COUNTS), len(pool)))
        for n in COUNTS:
            cctx = add_distractors(ctx, sample, n)
            draft = extractive_answer(q["q"], cctx)
            if draft == "INSUFFICIENT_CONTEXT":
                rows[n].append((True, False))
                continue
            v = verify_answer(draft, {c.id: c for c in cctx}, [c.id for c in cctx], question=q["q"],
                              min_coverage=p.min_coverage, min_relevance=p.min_relevance,
                              min_novelty=p.min_novelty, check_negation=p.check_negation)
            rows[n].append((not v.ok, v.ok and not answers_question(q, draft)))
    return {"split": "train+test", "min_relevance": MIN_RELEVANCE, "by_distractors": summarize(rows)}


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
        "command": "python3 evals/run_distractor_withhold.py "
                   + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, "
                    f"python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["by_distractors"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
