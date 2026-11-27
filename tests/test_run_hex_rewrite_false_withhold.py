import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_hex_rewrite_false_withhold",
    Path(__file__).resolve().parents[1] / "evals" / "run_hex_rewrite_false_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_needs_letter_digit_and_dedupes():
    a = NS(id="d#1", doc="d", text="A = 0xff\nB = 0x10\nC = 0x1")
    b = NS(id="d#2", doc="d", text="A = 0xff")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "0xff")]


def test_rewrites():
    assert mod.upper("0xab") == "0xAB"
    assert mod.decimal("0xff") == "255"


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
