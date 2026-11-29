import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_pow2_rewrite_false_withhold",
    Path(__file__).resolve().parents[1] / "evals" / "run_pow2_rewrite_false_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_pow2_lines_and_dedupes():
    a = NS(id="d#1", doc="d", text="A = 2**8\nB = 0x10\nC = 2**32 # note\nD = 2**8 - 1")
    b = NS(id="d#2", doc="d", text="A = 2**8")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "2**8"), ("C", "2**32")]


def test_decimal():
    assert mod.decimal("2**8") == "256"
    assert mod.decimal("2**256") == str(2 ** 256)


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
