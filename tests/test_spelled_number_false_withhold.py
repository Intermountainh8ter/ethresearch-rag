import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_spelled_number_false_withhold",
    Path(__file__).resolve().parents[1] / "evals" / "run_spelled_number_false_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_range_and_dedupe():
    a = NS(id="d#1", doc="d", text="A = 2\nB = 12\nC = 13\nD = 1\nE = 0x5\nF = 07")
    b = NS(id="d#2", doc="d", text="A = 2")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "2"), ("B", "12")]


def test_words():
    assert mod.word("8") == "eight"
    assert mod.next_word("12") == "thirteen"


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
