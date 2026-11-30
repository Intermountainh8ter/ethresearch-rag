import importlib.util
from pathlib import Path

from ethrag.ingest import Chunk

_p = Path(__file__).resolve().parents[1] / "evals" / "run_gold_rank_withhold.py"
_spec = importlib.util.spec_from_file_location("run_gold_rank_withhold", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _c(i, doc):
    return Chunk(id=i, doc=doc, title="t", section="s", text="x")


def test_reorder_stable():
    ctx = [_c("b#1", "b"), _c("a#1", "a"), _c("c#1", "c"), _c("a#2", "a")]
    assert [c.id for c in mod.reorder("first", ctx, "a")] == ["a#1", "a#2", "b#1", "c#1"]
    assert [c.id for c in mod.reorder("last", ctx, "a")] == ["b#1", "c#1", "a#1", "a#2"]


def test_summarize_difference():
    rows = {"first": [(False, False)] * 9 + [(True, False)],
            "last": [(True, False)] * 3 + [(False, True)] * 7}
    s = mod.summarize(rows)
    assert abs(s["rate_difference_last_minus_first"] - 0.2) < 1e-9
    assert s["last"]["released_wrong"]["k"] == 7
    assert s["enough_usable"] is False


def test_summarize_empty():
    s = mod.summarize({p: [] for p in mod.POSITIONS})
    assert s["rate_difference_last_minus_first"] is None
