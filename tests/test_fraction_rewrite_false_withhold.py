import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_fraction_rewrite_false_withhold",
    Path(__file__).resolve().parents[1] / "evals" / "run_fraction_rewrite_false_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_needs_value_ge_10_and_dedupes():
    a = NS(id="d#1", doc="d", text="A = 10\nB = 9\nC = 0x10\nD = 016")
    b = NS(id="d#2", doc="d", text="A = 10")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "10")]


def test_spellings():
    assert mod.dot_zero("255") == "255.0"
    assert mod.sci("1000000") == "1e6"
    assert mod.sci("100") == "1e2"
    assert mod.sci("10") is None
    assert mod.sci("1200") is None


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
