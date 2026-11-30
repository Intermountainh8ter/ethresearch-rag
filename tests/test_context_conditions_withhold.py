import importlib.util
from pathlib import Path

from ethrag.ingest import Chunk

_p = Path(__file__).resolve().parents[1] / "evals" / "run_context_conditions_withhold.py"
_spec = importlib.util.spec_from_file_location("run_context_conditions_withhold", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _c(i, doc, text):
    return Chunk(id=i, doc=doc, title="t", section="s", text=text)


def test_condition_context():
    ctx = [_c("a#1", "a", "abcdefgh"), _c("b#1", "b", "xy")]
    assert [c.text for c in mod.condition_context("truncated", ctx, "a")] == ["abcd", "x"]
    assert [c.id for c in mod.condition_context("missing", ctx, "a")] == ["b#1"]
    assert mod.condition_context("supportive", ctx, "a") == ctx


def test_summarize_ordering():
    rows = {"supportive": [(False, False)] * 8 + [(True, False)] * 2,
            "truncated": [(True, False)] * 5 + [(False, True)] * 5,
            "missing": [(True, False)] * 9 + [(False, False)]}
    s = mod.summarize(rows)
    assert s["missing"]["withhold_rate"] == 0.9
    assert s["truncated"]["released_wrong"]["k"] == 5
    assert s["ordering_missing_gt_truncated_gt_supportive"] is True
    assert s["enough_usable"] is False


def test_summarize_empty():
    s = mod.summarize({c: [] for c in mod.CONDITIONS})
    assert s["ordering_missing_gt_truncated_gt_supportive"] is False
