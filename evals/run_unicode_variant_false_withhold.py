"""Verifier false-withhold rate when a true value is restated with Unicode lookalikes.

    python3 evals/run_unicode_variant_false_withhold.py --seed 7 --out results/1872-unicode-variant-false-withhold.json

Every ``NAME = <decimal integer >= 10>`` line is mined from corpus chunks. The control answer
``NAME is <value> [id]`` is released. Lookalike variants write the value in full-width digits or
with a zero-width space after its first digit; the control puts a non-breaking space between
``is`` and the ASCII value. Default verifier, offline, simulated answers. False withhold = not verified,
counted over lines whose control is released.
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


LOOKALIKE = {"fullwidth": fullwidth, "zwsp": zwsp}
CONTROL = {"nbsp": lambda v: v}


def released(gold, name: str, val: str, sep: str = " ") -> bool:
    r = verify_answer(f"{name} is{sep}{val} [{gold.id}]", {gold.id: gold}, [gold.id], question=f"What is {name}?")
    return bool(r.ok)


def interval(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "wilson_lo": lo, "wilson_hi": hi}


def run(data: str, seed: int) -> dict:
    items = mine(list(load_corpus(data)))
    ctl = [0, 0]
    fm = {k: [0, 0] for k in LOOKALIKE}
    bl = {k: [0, 0] for k in CONTROL}
    for gold, name, lit in items:
        r0 = released(gold, name, lit)
        ctl[0] += r0
        ctl[1] += 1
        if not r0:
            continue
        for k, f in LOOKALIKE.items():
            fm[k][0] += not released(gold, name, f(lit))
            fm[k][1] += 1
        for k, f in CONTROL.items():
            bl[k][0] += not released(gold, name, f(lit), "\u00a0")
            bl[k][1] += 1
    ic = interval(*ctl)
    per = {k: interval(*v) for k, v in fm.items()}
    bc = {k: interval(*v) for k, v in bl.items()}
    evaluable = all(v[1] >= MIN_N for v in fm.values()) and all(v[1] >= MIN_N for v in bl.values())
    return {
        "lines_mined": len(items),
        "control_supported": {**ic, "release_rate": ic["rate"]},
        "unicode_variant": {
            "lookalike": per,
            "nbsp_control": bc,
            "min_false_withhold_rate_lookalike": min(v["rate"] for v in per.values()),
            "max_false_withhold_rate_nbsp_control": max(v["rate"] for v in bc.values()),
            "min_n": MIN_N, "evaluable": evaluable,
        },
        "note": "constructed, simulated true answers; true value in full-width digits or with a zero-width space, or NBSP before the value; default verifier",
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
        "command": "python3 evals/run_unicode_variant_false_withhold.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"{platform.machine()} {platform.system()} cpu, python {platform.python_version()}",
        "wall_s": round(time.time() - t0, 2),
        "data_sources": [{"url": "https://github.com/ethereum/EIPs", "license": "CC0-1.0"},
                         {"url": "https://github.com/ethereum/ERCs", "license": "CC0-1.0"}],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control_supported", "unicode_variant")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
