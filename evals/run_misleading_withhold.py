"""Withhold and released-wrong rates when gold chunks are swapped for look-alike chunks.

    python3 evals/run_misleading_withhold.py --seed 7 --out results/1216-misleading-withhold.json

Each gold-document chunk in the retrieved context is replaced by the chunk from a non-gold
document (not already in the context) with the highest content-word Jaccard overlap with it
(tie-break by chunk id). Population: answerable questions (train+test) whose offline
extractive answer from the unmodified context contains the reference value and whose context
holds gold chunks. Offline.
"""
from __future__ import annotations

import argparse
import json
import platform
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
MIN_USABLE = 100
CONDITIONS = ("supportive", "misleading")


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


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def swap_gold(ctx: list, gold_doc: str, pool: list, words: dict) -> list:
    """Replace each gold chunk by its best unused look-alike from pool (deterministic)."""
    used = {c.id for c in ctx}
    out = []
    for c in ctx:
        if c.doc != gold_doc:
            out.append(c)
            continue
        cw = words[c.id]
        best = None
        for d in pool:
            if d.id in used:
                continue
            key = (-jaccard(cw, words[d.id]), d.id)
            if best is None or key < best[0]:
                best = (key, d)
        if best is None:
            out.append(c)
            continue
        used.add(best[1].id)
        out.append(best[1])
    return out


def summarize(rows: dict[str, list[tuple[bool, bool]]]) -> dict:
    """rows[condition]: (withheld, released_wrong) per usable question."""
    out = {}
    for c in CONDITIONS:
        v = rows[c]
        w = rate(sum(x[0] for x in v), len(v))
        r = rate(sum(x[1] for x in v), len(v))
        out[c] = {"withhold_rate": w["rate"], "released_wrong_rate": r["rate"],
                  "withhold": w, "released_wrong": r}
    n = len(rows[CONDITIONS[0]])
    return {"conditions": out, "n_usable": n, "enough_usable": n >= MIN_USABLE}


def judge(p, q: dict, cctx: list) -> tuple[bool, bool]:
    draft = extractive_answer(q["q"], cctx)
    if draft == "INSUFFICIENT_CONTEXT":
        return True, False
    v = verify_answer(draft, {c.id: c for c in cctx}, [c.id for c in cctx], question=q["q"],
                      min_coverage=p.min_coverage, min_relevance=p.min_relevance,
                      min_novelty=p.min_novelty, check_negation=p.check_negation)
    return (not v.ok), (v.ok and not answers_question(q, draft))


def run(data: str, questions: str, seed: int) -> dict:
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    index = HybridIndex(chunks)
    p = RagPipeline(chunks, index=index, min_relevance=MIN_RELEVANCE)
    words = {c.id: content_words(c.text) for c in chunks}
    rows: dict[str, list[tuple[bool, bool]]] = {c: [] for c in CONDITIONS}
    for q in (x for x in train + test if x.get("answer")):
        ctx = p.retrieve(q["q"])
        gold_doc = q.get("gold_doc", "")
        if not ctx or not any(c.doc == gold_doc for c in ctx):
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not answers_question(q, raw):
            continue
        pool = [c for c in chunks if c.doc != gold_doc]
        rows["supportive"].append(judge(p, q, ctx))
        rows["misleading"].append(judge(p, q, swap_gold(ctx, gold_doc, pool, words)))
    return {"split": "train+test", "min_relevance": MIN_RELEVANCE, "seed": seed,
            **summarize(rows)}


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
        "command": "python3 evals/run_misleading_withhold.py "
                   + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, "
                    f"python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["conditions"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
