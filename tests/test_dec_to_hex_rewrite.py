import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_dec_to_hex_rewrite_false_withhold",
    Path(__file__).resolve().parents[1] / "evals" / "run_dec_to_hex_rewrite_false_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_needs_value_ge_16_and_dedupes():
    a = NS(id="d#1", doc="d", text="A = 255\nB = 15\nC = 0x10\nD = 016")
    b = NS(id="d#2", doc="d", text="A = 255")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "255")]


def test_rewrites():
    assert mod.hexed("255") == "0xff"
    assert mod.padded("255") == "0x00ff"
    assert mod.padded("4096") == "0x1000"
    assert mod.padded("65536") == "0x010000"


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
