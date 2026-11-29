"""Verifier false-withhold rate when a true decimal constant is restated with a '.0' fraction or as 1eN.

    python3 evals/run_fraction_rewrite_false_withhold.py --seed 7 --out results/929-fraction-rewrite-false-withhold.json

Every ``NAME = <decimal integer >= 10>`` line is mined from corpus chunks. The control answer
``NAME is <value>`` repeats the source spelling; the variants are ``NAME is <value>.0`` and, for round
values (digit followed by only zeros, at least two zeros), ``NAME is <d>e<N>``. All cite the chunk
holding the line. Default verifier, offline, simulated answers. False withhold = not verified, counted
over lines whose control is released.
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


def dot_zero(lit: str) -> str:
    return lit + ".0"


def sci(lit: str) -> str | None:
    """'1e6' style spelling for d followed by >= 2 zeros, else None."""
    m = re.fullmatch(r"([1-9])(0{2,})", lit)
    return f"{m.group(1)}e{len(m.group(2))}" if m else None


def released(gold, name: str, val: str) -> bool:
    r = verify_answer(f"{name} is {val} [{gold.id}]", {gold.id: gold}, [gold.id], question=f"What is {name}?")
    return bool(r.ok)


def interval(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "wilson_lo": lo, "wilson_hi": hi}


def run(data: str, seed: int) -> dict:
    items = mine(list(load_corpus(data)))
    ctl = [0, 0]
    dz = [0, 0]
    sc = [0, 0]
    for gold, name, lit in items:
        r0 = released(gold, name, lit)
        ctl[0] += r0
        ctl[1] += 1
        if not r0:
            continue
        dz[0] += not released(gold, name, dot_zero(lit))
        dz[1] += 1
        s = sci(lit)
        if s:
            sc[0] += not released(gold, name, s)
            sc[1] += 1
    idz, isc, ic = interval(*dz), interval(*sc), interval(*ctl)
    return {
        "lines_mined": len(items),
        "control_supported": {**ic, "release_rate": ic["rate"]},
        "fraction_rewrite": {
            "false_withhold_rate_dot_zero": idz["rate"],
            "false_withhold_rate_sci": isc["rate"],
            "dot_zero": idz, "sci": isc,
            "min_n": MIN_N, "evaluable": dz[1] >= MIN_N,
        },
        "note": "constructed, simulated true answers; decimal constant restated with .0 fraction or 1eN; default verifier",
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
        "command": "python3 evals/run_fraction_rewrite_false_withhold.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"},
                         {"url": "https://github.com/ethereum/ERCs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control_supported", "fraction_rewrite")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
