"""False-withhold rate of verbatim-answerable EIP questions by question type (constant vs not).

    python3 evals/run_false_withhold_by_type.py --seed 7 --out results/1206-false-withhold-by-type.json

Population: answerable questions (train+test) whose offline extractive answer contains the
reference value. Offline.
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
from ethrag.verify import claim_tokens, content_words
from ethrag.verifyeval import wilson

THRESHOLDS = [0.4, 0.1]
MIN_NONCONSTANT = 30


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


def summarize(rows: list[tuple[str, bool]]) -> dict:
    """rows: (question type, withheld) per usable question."""
    groups = {"constant": [], "concept": [], "multihop": [], "nonconstant": []}
    for typ, withheld in rows:
        key = "constant" if typ == "constant" else "nonconstant"
        groups[key].append(withheld)
        if typ in groups and typ != "constant":
            groups[typ].append(withheld)
    per = {g: rate(sum(v), len(v)) for g, v in groups.items()}
    c, nc = per["constant"]["rate"], per["nonconstant"]["rate"]
    diff = nc - c if c is not None and nc is not None else None
    return {"per_type": per, "rate_difference_nonconstant_minus_constant": diff,
            "enough_nonconstant": per["nonconstant"]["n"] >= MIN_NONCONSTANT}


def run(data: str, questions: str, seed: int) -> dict:
    random.seed(seed)
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    index = HybridIndex(chunks)
    pipes = {t: RagPipeline(chunks, index=index, min_relevance=t) for t in THRESHOLDS}
    base = pipes[THRESHOLDS[0]]
    rows: dict[float, list[tuple[str, bool]]] = {t: [] for t in THRESHOLDS}
    for q in (x for x in train + test if x.get("answer")):
        ctx = base.retrieve(q["q"])
        if not ctx:
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not answers_question(q, raw):
            continue
        ids = [c.id for c in ctx]
        for t, p in pipes.items():
            rows[t].append((q.get("type", "unknown"), not p.verify(q["q"], raw, ids).ok))
    out = {"split": "train+test", "thresholds": THRESHOLDS}
    main_t, other_t = THRESHOLDS
    out["by_type"] = {"min_relevance": main_t, **summarize(rows[main_t])}
    out["by_type_at_0_1"] = {"min_relevance": other_t, **summarize(rows[other_t])}
    return out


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
        "command": "python3 evals/run_false_withhold_by_type.py "
                   + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("by_type", "by_type_at_0_1")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
