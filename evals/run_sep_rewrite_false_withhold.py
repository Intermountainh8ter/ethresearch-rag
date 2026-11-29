"""Verifier false-withhold rate when a true decimal constant is restated with thousands separators.

    python3 evals/run_sep_rewrite_false_withhold.py --seed 7 --out results/892-sep-rewrite-false-withhold.json

Every ``NAME = <decimal integer >= 1000>`` line is mined from corpus chunks. The control
answer ``NAME is <value>`` repeats the source spelling; the variants restate it with comma or
underscore thousands separators. All cite the chunk holding the line. Default verifier,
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

LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*) = ([1-9][0-9]{3,})$")
MIN_N = 30


def mine(chunks: list) -> list[tuple]:
    """(chunk, name, decimal literal) per unique (doc, name, value) line ."""
    seen: set[tuple] = set()
    out = []
    for c in chunks:
        for ln in c.text.splitlines():
            m = LINE.match(ln.strip())
            if not m:
                continue
            key = (c.doc, m.group(1), m.group(2))
            if key in seen:
                continue
            seen.add(key)
            out.append((c, m.group(1), m.group(2)))
    return out


def comma(lit: str) -> str:
    return f"{int(lit):,}"


def underscore(lit: str) -> str:
    return f"{int(lit):,}".replace(",", "_")


def released(gold, name: str, val: str) -> bool:
    r = verify_answer(f"{name} is {val} [{gold.id}]", {gold.id: gold}, [gold.id], question=f"What is {name}?")
    return bool(r.ok)


def interval(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "wilson_lo": lo, "wilson_hi": hi}


def run(data: str, seed: int) -> dict:
    items = mine(list(load_corpus(data)))
    ctl = [0, 0]
    cm = [0, 0]
    us = [0, 0]
    for gold, name, lit in items:
        r0 = released(gold, name, lit)
        ctl[0] += r0
        ctl[1] += 1
        if not r0:
            continue
        cm[0] += not released(gold, name, comma(lit))
        cm[1] += 1
        us[0] += not released(gold, name, underscore(lit))
        us[1] += 1
    iu, idc, ic = interval(*cm), interval(*us), interval(*ctl)
    return {
        "lines_mined": len(items),
        "control_supported": {**ic, "release_rate": ic["rate"]},
        "sep_rewrite": {
            "false_withhold_rate_comma": iu["rate"],
            "false_withhold_rate_underscore": idc["rate"],
            "comma": iu, "underscore": idc,
            "min_n": MIN_N, "evaluable": cm[1] >= MIN_N,
        },
        "note": "constructed, simulated true answers; decimal literal restated with comma or underscore separators; default verifier",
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
        "command": "python3 evals/run_sep_rewrite_false_withhold.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"},
                         {"url": "https://github.com/ethereum/ERCs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control_supported", "sep_rewrite")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
