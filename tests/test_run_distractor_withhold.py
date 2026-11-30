import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "evals" / "run_distractor_withhold.py"
_spec = importlib.util.spec_from_file_location("run_distractor_withhold", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_add_distractors_nested():
    ctx, sample = ["g"], ["a", "b", "c"]
    assert mod.add_distractors(ctx, sample, 0) == ["g"]
    assert mod.add_distractors(ctx, sample, 2) == ["g", "a", "b"]
    assert ctx == ["g"]


def test_slope():
    assert abs(mod.slope([0, 2, 4, 8], [0.1, 0.2, 0.3, 0.5]) - 0.05) < 1e-9


def test_summarize_slope_and_empty():
    rows = {0: [(False, False)] * 10, 2: [(False, False)] * 10,
            4: [(True, False)] * 5 + [(False, True)] * 5, 8: [(True, False)] * 10}
    s = mod.summarize(rows)
    assert s["slope_withhold_per_chunk"] > 0
    assert s["counts"]["4"]["released_wrong"]["k"] == 5
    assert s["enough_usable"] is False
    e = mod.summarize({c: [] for c in mod.COUNTS})
    assert e["slope_withhold_per_chunk"] is None
