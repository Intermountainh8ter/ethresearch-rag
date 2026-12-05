"""Verifier false-withhold rate when the citation follows the sentence-final period.

    python3 evals/run_citation_placement_false_withhold.py --seed 7 --out results/1874-citation-placement-false-withhold.json

Every ``NAME = <decimal integer >= 10>`` line is mined from corpus chunks. The control answer
``NAME is <value> [id].`` (citation before the period) is checked first; the variants write
``NAME is <value>. [id]`` (space) and ``NAME is <value>.\n[id]`` (newline). Default verifier,
offline, simulated answers. False withhold = not verified, counted over lines whose control is released.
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

from ethrag.ingest import load_corpus
from ethrag.verify import verify_answer
from ethrag.verifyeval import wilson

LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*) = ([0-9]+)$")
MIN_N = 30


def mine(chunks: list) -> list[tuple]:
    """(chunk, name, decimal literal) per unique (doc, name, value) line with value >= 10."""
    seen: set[tuple] = set()
    out = []
    for c in chunks:
        for ln in c.text.splitlines():
            m = LINE.match(ln.strip())
            if not m or int(m.group(2)) < 10 or (len(m.group(2)) > 1 and m.group(2)[0] == "0"):
                continue
            key = (c.doc, m.group(1), m.group(2))
            if key in seen:
                continue
            seen.add(key)
            out.append((c, m.group(1), m.group(2)))
    return out


def fullwidth(v: str) -> str:
    return "".join(chr(ord(ch) + 0xFEE0) for ch in v)


def zwsp(v: str) -> str:
    return v[0] + "\u200b" + v[1:]


AFTER = {"space": ". ", "newline": ".\n"}
CONTROL = {"before_period": " "}


def released(gold, name: str, val: str, mode: str = "before") -> bool:
    """mode: 'before' puts the citation before the period; otherwise the separator after the period."""
    cite = f"[{gold.id}]"
    ans = f"{name} is {val} {cite}." if mode == "before" else f"{name} is {val}{mode}{cite}"
    r = verify_answer(ans, {gold.id: gold}, [gold.id], question=f"What is {name}?")
    return bool(r.ok)


def interval(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "wilson_lo": lo, "wilson_hi": hi}


def run(data: str, seed: int) -> dict:
    items = mine(list(load_corpus(data)))
    ctl = [0, 0]
    fm = {k: [0, 0] for k in AFTER}
    for gold, name, lit in items:
        r0 = released(gold, name, lit)
        ctl[0] += r0
        ctl[1] += 1
        if not r0:
            continue
        for k, sep in AFTER.items():
            fm[k][0] += not released(gold, name, lit, sep)
            fm[k][1] += 1
    ic = interval(*ctl)
    per = {k: interval(*v) for k, v in fm.items()}
    evaluable = all(v[1] >= MIN_N for v in fm.values())
    return {
        "lines_mined": len(items),
        "control_supported": {**ic, "release_rate": ic["rate"], "false_withhold_rate": 1 - ic["rate"]},
        "citation_placement": {
            "after_period": per,
            "min_false_withhold_rate_after_period": min(v["rate"] for v in per.values()),
            "before_period_control_false_withhold_rate": 1 - ic["rate"],
            "min_n": MIN_N, "evaluable": evaluable,
        },
        "note": "constructed, simulated true answers; citation placed after the sentence-final period (space or newline) versus before it; default verifier",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.time()
    res = run(a.data, a.seed)
    res["provenance"] = {
        "started_at": started, "seeds": [a.seed],
        "command": "python3 evals/run_citation_placement_false_withhold.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"},
                         {"url": "https://github.com/ethereum/ERCs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control_supported", "citation_placement")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
