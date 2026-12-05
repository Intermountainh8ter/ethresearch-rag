import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_markdown_format_false_withhold",
    Path(__file__).resolve().parents[1] / "evals" / "run_markdown_format_false_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_needs_value_ge_10_and_dedupes():
    a = NS(id="d#1", doc="d", text="A = 10\nB = 9\nC = 0x10\nD = 016")
    b = NS(id="d#2", doc="d", text="A = 10")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "10")]


def test_formats():
    assert mod.FORMATS["backtick"]("8") == "`8`"
    assert mod.FORMATS["bold"]("8") == "**8**"
    assert mod.FORMATS["trailing_period"]("8") == "8."


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
