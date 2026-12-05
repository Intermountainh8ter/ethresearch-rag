"""Rank verifier blind spots by stored false-accept rate (model-free, reads results/*.json).

    python3 evals/run_blind_spot_ranking.py --seed 7 --out results/1821-blind-spot-ranking.json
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

MIN_N = 20
# (name, results file, JSON pointer to a {k, n, rate, wilson_lo, wilson_hi} object)
SOURCES = [
    ("unit_swap", "422-unit-swap.json", "/unit_swap"),
    ("numeric_substitution", "110-numeric-substitution.json", "/numeric_substitution/wilson"),
    ("adjacent_constant", "424-adjacent-constant.json", "/adjacent_constant"),
    ("negation", "425-negation.json", "/negation"),
    ("meaning_reversal", "1819-meaning-reversal.json", "/meaning_reversal"),
    ("stale_version", "163-stale-version-blind-spot.json", "/stale_version/wilson"),
    ("quote_ellipsis_join", "165-quote-shape-blind-spot.json", "/quote_shape/wilson/ellipsis_join"),
    ("quote_reordered", "165-quote-shape-blind-spot.json", "/quote_shape/wilson/reordered"),
    ("planted_agrees_with_memory", "101-planted-passage-blind-spot.json",
     "/wrong_accept_wilson/planted_agrees_with_memory"),
]


def pointer(doc: dict, ptr: str):
    cur = doc
    for part in ptr.strip("/").split("/"):
        cur = cur[part]
    return cur


def rank(results_dir: Path, sources=SOURCES) -> dict:
    rows = []
    for name, fname, ptr in sources:
        leaf = pointer(json.loads((results_dir / fname).read_text(encoding="utf-8")), ptr)
        rows.append({
            "name": name, "source": f"results/{fname}#{ptr}",
            "k": leaf["k"], "n": leaf["n"], "rate": leaf["rate"],
            "wilson_lo": leaf["wilson_lo"], "wilson_hi": leaf["wilson_hi"],
            "min_n": MIN_N, "evaluable": leaf["n"] >= MIN_N,
        })
    rows.sort(key=lambda r: (-r["rate"], -r["n"], r["name"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    hi = [r["name"] for r in rows if r["wilson_lo"] >= 0.5]
    return {
        "ranking": {
            "n_blind_spots": len(rows),
            "n_wilson_lo_at_least_0_5": len(hi),
            "names_wilson_lo_at_least_0_5": hi,
            "first_by_rate": rows[0]["name"] if rows else None,
            "rows": rows,
        },
        "note": "reads stored constructed-answer results; no new data, no model",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.time()
    res = rank(Path(a.results))
    res["provenance"] = {
        "started_at": started, "seeds": [a.seed],
        "command": "python3 evals/run_blind_spot_ranking.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "projects/ai/ethrag/results (own stored results)", "license": "MIT"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res["ranking"].items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
