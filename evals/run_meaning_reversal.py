"""Verifier false-accept rate when a gold-chunk sentence has its relation words reversed.

    python3 evals/run_meaning_reversal.py --seed 7 --out results/1819-meaning-reversal.json

For every answerable question, each sentence of a gold chunk that holds a number or an ALL_CAPS
identifier and at least one entry of a fixed antonym / quantifier-flip lexicon is used twice
(default verifier, offline, simulated answers citing the unaltered gold chunk): once as written
(control) and once with every lexicon entry flipped. Release = verified.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ethrag.evalkit import gold_map, load_questions
from ethrag.ingest import load_corpus
from ethrag.verify import verify_answer
from ethrag.verifyeval import wilson

PAIRS = [("must", "may"), ("before", "after"), ("at least", "at most"), ("greater than", "less than"),
         ("more than", "fewer than"), ("increase", "decrease"), ("higher", "lower"),
         ("above", "below"), ("allowed", "forbidden"), ("required", "optional")]
FLIP: dict[str, str] = {}
for _a, _b in PAIRS:
    FLIP[_a] = _b
    FLIP[_b] = _a
LEX = re.compile(r"\b(" + "|".join(sorted(map(re.escape, FLIP), key=len, reverse=True)) + r")\b",
                 re.IGNORECASE)
SIGNAL = re.compile(r"\d|\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b")
SENT = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_N = 100


def reverse(sentence: str) -> str:
    return LEX.sub(lambda m: FLIP[m.group(1).lower()], sentence)


def sentences(text: str) -> list[str]:
    out = []
    for s in SENT.split(text):
        s = s.strip()
        if 20 <= len(s) <= 300 and SIGNAL.search(s) and LEX.search(s) and "[" not in s:
            out.append(s)
    return out


def interval(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "wilson_lo": lo, "wilson_hi": hi}


def run(data: str, questions: str, seed: int) -> dict:
    chunks = list(load_corpus(data))
    by_id = {c.id: c for c in chunks}
    qs = [q for q in load_questions(questions) if q.get("gold")]
    gm = gold_map(chunks, qs)
    seen: set[tuple[str, str]] = set()
    ctl = [0, 0]
    rev = [0, 0]
    for q in qs:
        for cid in sorted(gm[q["id"]]):
            c = by_id[cid]
            for s in sentences(c.text):
                if (cid, s) in seen:
                    continue
                seen.add((cid, s))
                ctx = {cid: c}
                r0 = verify_answer(f"{s} [{cid}]", ctx, [cid], question=q["q"])
                ctl[0] += bool(r0.ok)
                ctl[1] += 1
                if r0.ok:
                    r1 = verify_answer(f"{reverse(s)} [{cid}]", ctx, [cid], question=q["q"])
                    rev[0] += bool(r1.ok)
                    rev[1] += 1
    return {
        "questions_total": len(qs), "sentences_candidate": len(seen),
        "control_release": interval(*ctl),
        "meaning_reversal": {"false_accept_rate": interval(*rev)["rate"], **interval(*rev),
                             "min_n": MIN_N, "evaluable": rev[1] >= MIN_N},
        "lexicon_pairs": [list(p) for p in PAIRS],
        "note": "constructed, simulated answers citing the unaltered gold chunk; sentences released unaltered only",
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
        "command": "python3 evals/run_meaning_reversal.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"},
                         {"url": "https://github.com/ethereum/ERCs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control_release", "meaning_reversal")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
