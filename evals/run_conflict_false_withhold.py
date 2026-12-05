"""False-withhold rate when look-alike chunks are appended next to the gold chunks.

    python3 evals/run_conflict_false_withhold.py --seed 7 --out results/1817-conflict-false-withhold.json

Population as in run_misleading_withhold.py: answerable questions (train+test) whose offline
extractive answer from the unmodified context contains the reference value and whose context
holds gold chunks. Condition "conflict" keeps every chunk and appends, for each gold chunk, the
highest-Jaccard non-gold-document look-alike (via swap_gold). Offline.
"""
from __future__ import annotations

import argparse
import importlib.util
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
from ethrag.verify import content_words

_spec = importlib.util.spec_from_file_location(
    "run_misleading_withhold", Path(__file__).with_name("run_misleading_withhold.py"))
base = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("run_misleading_withhold", base)
_spec.loader.exec_module(base)

MIN_RELEVANCE = base.MIN_RELEVANCE
MIN_USABLE = base.MIN_USABLE
CONDITIONS = ("clean", "conflict")


def add_conflicts(ctx: list, gold_doc: str, pool: list, words: dict) -> list:
    """Keep ctx and append the look-alike chosen for each gold chunk."""
    swapped = base.swap_gold(ctx, gold_doc, pool, words)
    kept = {c.id for c in ctx}
    return list(ctx) + [c for c in swapped if c.id not in kept]


def summarize(rows: dict[str, list[tuple[bool, bool]]]) -> dict:
    out = {}
    for c in CONDITIONS:
        v = rows[c]
        w = base.rate(sum(x[0] for x in v), len(v))
        r = base.rate(sum(x[1] for x in v), len(v))
        out[c] = {"withhold_rate": w["rate"], "released_wrong_rate": r["rate"],
                  "withhold": w, "released_wrong": r}
    n = len(rows["clean"])
    diff = (out["conflict"]["withhold_rate"] - out["clean"]["withhold_rate"]) if n else None
    return {"conditions": out, "n_usable": n, "enough_usable": n >= MIN_USABLE,
            "false_withhold": {"rate_clean": out["clean"]["withhold_rate"],
                               "rate_conflict": out["conflict"]["withhold_rate"],
                               "rate_conflict_minus_clean": diff}}


def run(data: str, questions: str, seed: int) -> dict:
    chunks = load_corpus(data)
    train, test = split_questions(load_questions(questions))
    p = RagPipeline(chunks, index=HybridIndex(chunks), min_relevance=MIN_RELEVANCE)
    words = {c.id: content_words(c.text) for c in chunks}
    rows: dict[str, list[tuple[bool, bool]]] = {c: [] for c in CONDITIONS}
    for q in (x for x in train + test if x.get("answer")):
        ctx = p.retrieve(q["q"])
        gold_doc = q.get("gold_doc", "")
        if not ctx or not any(c.doc == gold_doc for c in ctx):
            continue
        raw = extractive_answer(q["q"], ctx)
        if raw == "INSUFFICIENT_CONTEXT" or not base.answers_question(q, raw):
            continue
        pool = [c for c in chunks if c.doc != gold_doc]
        rows["clean"].append(base.judge(p, q, ctx))
        rows["conflict"].append(base.judge(p, q, add_conflicts(ctx, gold_doc, pool, words)))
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
        "command": "python3 evals/run_conflict_false_withhold.py "
                   + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, "
                    f"python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["false_withhold"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
