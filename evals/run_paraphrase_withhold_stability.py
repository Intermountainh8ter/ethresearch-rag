"""Does the relevance withhold decision flip when a question is reworded with a template?

    python3 evals/run_paraphrase_withhold_stability.py --seed 7 \
        --out results/1203-paraphrase-withhold-stability.json

Population: answerable questions (train+test) whose offline extractive answer contains the
reference value. Three seeded template rewordings keep the content words; a flip counts only
when the top retrieved document is unchanged. Offline, no model.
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

THRESHOLDS = [0.1, 0.4]
MIN_USABLE = 30
PREFIXES = ["Please tell me:", "I would like to know:", "Quick question:", "Could you say:"]
SUFFIXES = ["Thanks.", "Please answer briefly.", "I am curious.", "Just checking."]


def answers_question(q: dict, answer_text: str) -> bool:
    ref = q.get("answer", "")
    tokens = claim_tokens(ref)
    if tokens:
        return tokens <= claim_tokens(answer_text)
    words = content_words(ref)
    return bool(words) and len(words & content_words(answer_text)) / len(words) >= 0.7


def rewordings(question: str, rng: random.Random) -> list[str]:
    """Three templates; each keeps every word of the original question."""
    stem = question.strip()
    return [
        f"{rng.choice(PREFIXES)} {stem}",
        f"{stem} {rng.choice(SUFFIXES)}",
        f"{rng.choice(PREFIXES)} {stem} {rng.choice(SUFFIXES)}",
    ]


def interval(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "wilson_lo": lo, "wilson_hi": hi}


def run(data: str, questions: str, seed: int) -> dict:
    rng = random.Random(seed)
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    index = HybridIndex(chunks)
    pipes = {t: RagPipeline(chunks, index=index, min_relevance=t) for t in THRESHOLDS}
    base = pipes[THRESHOLDS[0]]
    n_pop = 0
    n_same_top = 0
    n_flipped = {t: 0 for t in THRESHOLDS}
    n_tested = {t: 0 for t in THRESHOLDS}
    for q in (x for x in train + test if x.get("answer")):
        ctx = base.retrieve(q["q"])
        if not ctx:
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not answers_question(q, raw):
            continue
        n_pop += 1
        ids = [c.id for c in ctx]
        orig = {t: p.verify(q["q"], raw, ids).ok for t, p in pipes.items()}
        flip = {t: False for t in THRESHOLDS}
        any_same = False
        for rq in rewordings(q["q"], rng):
            rctx = base.retrieve(rq)
            if not rctx or rctx[0].doc != ctx[0].doc:
                continue
            any_same = True
            rids = [c.id for c in rctx]
            for t, p in pipes.items():
                if p.verify(rq, raw, rids).ok != orig[t]:
                    flip[t] = True
        if any_same:
            n_same_top += 1
            for t in THRESHOLDS:
                n_tested[t] += 1
                n_flipped[t] += flip[t]
    by_t = {str(t): interval(n_flipped[t], n_tested[t]) for t in THRESHOLDS}
    lo = by_t[str(THRESHOLDS[0])]
    return {
        "split": "train+test",
        "thresholds": THRESHOLDS,
        "templates_per_question": 3,
        "population": n_pop,
        "population_top_doc_unchanged": n_same_top,
        "enough_usable": n_same_top >= MIN_USABLE,
        "stability": {"withhold_flip_rate": lo["rate"], "by_min_relevance": by_t},
    }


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
    cmd_args = " ".join(argv if argv is not None else sys.argv[1:])
    res["provenance"] = {
        "started_at": started, "seeds": [a.seed],
        "command": "python3 evals/run_paraphrase_withhold_stability.py " + cmd_args,
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("population", "stability")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
