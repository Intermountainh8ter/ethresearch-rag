import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

_p = Path(__file__).resolve().parents[1] / "evals" / "run_conflict_false_withhold.py"
_spec = importlib.util.spec_from_file_location("run_conflict_false_withhold", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_add_conflicts_keeps_gold_and_appends_lookalike():
    g = NS(id="g1", doc="gold")
    o = NS(id="o1", doc="other")
    near = NS(id="n1", doc="x")
    far = NS(id="f1", doc="y")
    words = {"g1": {"a", "b"}, "o1": {"z"}, "n1": {"a", "b", "c"}, "f1": {"q"}}
    out = mod.add_conflicts([g, o], "gold", [far, near], words)
    assert [c.id for c in out] == ["g1", "o1", "n1"]


def test_add_conflicts_exhausted_pool():
    g = NS(id="g1", doc="gold")
    assert mod.add_conflicts([g], "gold", [], {"g1": {"k"}}) == [g]


def test_summarize_difference():
    rows = {"clean": [(False, False)] * 100,
            "conflict": [(True, False)] * 20 + [(False, False)] * 80}
    s = mod.summarize(rows)
    assert abs(s["false_withhold"]["rate_conflict_minus_clean"] - 0.2) < 1e-12
    assert s["enough_usable"] is True
