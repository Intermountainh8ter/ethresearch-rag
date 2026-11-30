import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

_p = Path(__file__).resolve().parents[1] / "evals" / "run_misleading_withhold.py"
_spec = importlib.util.spec_from_file_location("run_misleading_withhold", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_jaccard():
    assert mod.jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert mod.jaccard(set(), set()) == 0.0


def test_swap_gold_picks_closest_and_keeps_others():
    g = NS(id="g1", doc="gold")
    o = NS(id="o1", doc="other")
    near = NS(id="n1", doc="x")
    far = NS(id="f1", doc="y")
    words = {"g1": {"a", "b"}, "o1": {"z"}, "n1": {"a", "b", "c"}, "f1": {"q"}}
    out = mod.swap_gold([g, o], "gold", [far, near], words)
    assert [c.id for c in out] == ["n1", "o1"]


def test_swap_gold_tiebreak_and_exhausted_pool():
    g1, g2 = NS(id="g1", doc="gold"), NS(id="g2", doc="gold")
    a, b = NS(id="b", doc="x"), NS(id="a", doc="y")
    words = {"g1": {"k"}, "g2": {"k"}, "a": {"k"}, "b": {"k"}}
    out = mod.swap_gold([g1, g2], "gold", [a, b], words)
    assert [c.id for c in out] == ["a", "b"]
    out = mod.swap_gold([g1], "gold", [], words)
    assert out == [g1]


def test_summarize():
    rows = {"supportive": [(False, False)] * 100,
            "misleading": [(True, False)] * 60 + [(False, True)] * 40}
    s = mod.summarize(rows)
    assert s["conditions"]["misleading"]["released_wrong_rate"] == 0.4
    assert s["conditions"]["supportive"]["released_wrong"]["k"] == 0
    assert s["enough_usable"] is True
