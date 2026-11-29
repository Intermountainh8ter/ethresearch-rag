import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_sep_rewrite_false_withhold",
    Path(__file__).resolve().parents[1] / "evals" / "run_sep_rewrite_false_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_needs_four_digits_and_dedupes():
    a = NS(id="d#1", doc="d", text="A = 32768\nB = 999\nC = 0x10\nD = 1_000")
    b = NS(id="d#2", doc="d", text="A = 32768")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "32768")]


def test_rewrites():
    assert mod.comma("1000000") == "1,000,000"
    assert mod.underscore("1000000") == "1_000_000"


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
