"""Which verifier check causes the false withholds of verbatim-answerable EIP questions?

    python3 evals/run_false_withhold_by_cause.py --seed 7 --out results/1205-false-withhold-by-cause.json

Population: answerable questions (train+test) whose offline extractive answer contains the
reference value. A withhold is assigned to the cause of the first verifier issue. Offline.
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
CAUSES = ["relevance", "unsupported_claim", "citation", "uncited", "other"]
MIN_FALSE_WITHHOLDS = 10


def answers_question(q: dict, answer_text: str) -> bool:
    ref = q.get("answer", "")
    tokens = claim_tokens(ref)
    if tokens:
        return tokens <= claim_tokens(answer_text)
    words = content_words(ref)
    return bool(words) and len(words & content_words(answer_text)) / len(words) >= 0.7


def issue_type(issue: str) -> str:
    for prefix, name in (("answer relevance", "relevance"), ("answer does not mention", "relevance"),
                         ("answer states no value", "relevance"),
                         ("unsupported claim", "unsupported_claim"), ("uncited", "uncited"),
                         ("citation", "citation")):
        if issue.startswith(prefix):
            return name
    return "other"


def cause_of(issues: list[str]) -> str:
    return issue_type(issues[0]) if issues else "other"


def summarize(causes: list[str], n_pop: int) -> dict:
    total = len(causes)
    by_cause = {}
    for c in CAUSES:
        k = causes.count(c)
        _p, lo, hi = wilson(k, total)
        by_cause[c] = {"k": k, "n": total, "share": k / total if total else None,
                       "wilson_lo": lo, "wilson_hi": hi}
    return {"population": n_pop, "false_withholds": total,
            "false_withhold_rate": total / n_pop if n_pop else None,
            "enough_false_withholds": total >= MIN_FALSE_WITHHOLDS, "by_cause": by_cause}


def run(data: str, questions: str, seed: int) -> dict:
    random.seed(seed)
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    index = HybridIndex(chunks)
    pipes = {t: RagPipeline(chunks, index=index, min_relevance=t) for t in THRESHOLDS}
    base = pipes[THRESHOLDS[0]]
    pop = 0
    causes: dict[float, list[str]] = {t: [] for t in THRESHOLDS}
    for q in (x for x in train + test if x.get("answer")):
        ctx = base.retrieve(q["q"])
        if not ctx:
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not answers_question(q, raw):
            continue
        pop += 1
        ids = [c.id for c in ctx]
        for t, p in pipes.items():
            v = p.verify(q["q"], raw, ids)
            if not v.ok:
                causes[t].append(cause_of(v.issues))
    out = {"split": "train+test", "thresholds": THRESHOLDS}
    main_t, other_t = THRESHOLDS
    out["false_withhold"] = {"min_relevance": main_t, **summarize(causes[main_t], pop)}
    out["false_withhold_at_0_1"] = {"min_relevance": other_t, **summarize(causes[other_t], pop)}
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
        "command": "python3 evals/run_false_withhold_by_cause.py "
                   + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("false_withhold", "false_withhold_at_0_1")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
