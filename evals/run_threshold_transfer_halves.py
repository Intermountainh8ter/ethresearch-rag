"""Does a min_relevance threshold calibrated on one document-disjoint half transfer to the other?

    python3 evals/run_threshold_transfer_halves.py --seed 7 --out results/1199-threshold-transfer-halves.json

Population: answerable questions (train+test) whose offline extractive answer contains the
reference value. Halves: sha256 parity of the doc owning the top retrieved chunk. Offline.
"""
from __future__ import annotations

import argparse
import hashlib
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

GRID = [0.1, 0.25, 0.4, 0.55, 0.7, 0.9]
CAL_MAX = 0.05
MIN_USABLE = 30


def answers_question(q: dict, answer_text: str) -> bool:
    ref = q.get("answer", "")
    tokens = claim_tokens(ref)
    if tokens:
        return tokens <= claim_tokens(answer_text)
    words = content_words(ref)
    return bool(words) and len(words & content_words(answer_text)) / len(words) >= 0.7


def issue_type(issue: str) -> str:
    for prefix, name in (("answer relevance", "relevance"), ("answer novelty", "novelty"),
                         ("answer does not mention", "relevance"), ("answer states no value", "relevance"),
                         ("unsupported claim", "unsupported_claim"), ("uncited", "uncited"),
                         ("citation", "citation"), ("unit mismatch", "unit"), ("range", "range"),
                         ("malformed range", "range"), ("negation", "negation")):
        if issue.startswith(prefix):
            return name
    if "coverage" in issue:
        return "coverage"
    return "other"


def interval(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "wilson_lo": lo, "wilson_hi": hi}


def half_of(doc: str) -> int:
    return int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 2


def run(data: str, questions: str, seed: int) -> dict:
    random.seed(seed)
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    index = HybridIndex(chunks)
    pipes = {t: RagPipeline(chunks, index=index, min_relevance=t) for t in GRID}
    base = pipes[GRID[0]]
    # per half: population size and per-threshold withhold count
    pop = [0, 0]
    wh = [{t: 0 for t in GRID}, {t: 0 for t in GRID}]
    for q in (x for x in train + test if x.get("answer")):
        ctx = base.retrieve(q["q"])
        if not ctx:
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not answers_question(q, raw):
            continue
        h = half_of(ctx[0].doc)
        pop[h] += 1
        ids = [c.id for c in ctx]
        for t, p in pipes.items():
            if not p.verify(q["q"], raw, ids).ok:
                wh[h][t] += 1
    directions = []
    for cal, held in ((0, 1), (1, 0)):
        rates = {t: wh[cal][t] / pop[cal] if pop[cal] else None for t in GRID}
        ok = [t for t in GRID if rates[t] is not None and rates[t] <= CAL_MAX]
        chosen = max(ok) if ok else None
        d = {"calibration_half": cal, "heldout_half": held, "n_calibration": pop[cal],
             "n_heldout": pop[held], "chosen_threshold": chosen,
             "calibration_rate_by_threshold": rates}
        if chosen is not None:
            d["calibration"] = interval(wh[cal][chosen], pop[cal])
            d["heldout"] = interval(wh[held][chosen], pop[held])
            d["gap"] = d["heldout"]["rate"] - d["calibration"]["rate"]
        directions.append(d)
    gaps = [d["gap"] for d in directions if "gap" in d]
    usable = all(n >= MIN_USABLE for n in pop)
    return {
        "split": "train+test",
        "grid": GRID,
        "calibration_max_rate": CAL_MAX,
        "halves_population": pop,
        "enough_usable_per_half": usable,
        "transfer": {
            "directions": directions,
            "false_withhold_gap_between_halves": sum(gaps) / len(gaps) if len(gaps) == 2 else None,
            "max_heldout_rate": max((d["heldout"]["rate"] for d in directions if "heldout" in d), default=None),
        },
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
    res["provenance"] = {
        "started_at": started, "seeds": [a.seed],
        "command": "python3 evals/run_threshold_transfer_halves.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("halves_population", "transfer")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
