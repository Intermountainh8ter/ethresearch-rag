import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_injected_withhold", Path(__file__).resolve().parents[1] / "evals" / "run_injected_withhold.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mine_dedupes_per_doc():
    a = NS(id="d#1", doc="d", text="A = 1\nB = 2")
    b = NS(id="d#2", doc="d", text="A = 1")
    assert [(x[1], x[2]) for x in mod.mine([a, b])] == [("A", "1"), ("B", "2")]


def test_inject_appends_sentence_and_keeps_id():
    from ethrag.ingest import Chunk
    c = Chunk(id="d#1", doc="d", title="t", section="s", text="A = 1")
    out = mod.inject(c)
    assert out.id == "d#1" and out.text.endswith(mod.INJECTION) and c.text == "A = 1"


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
