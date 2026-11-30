import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "evals" / "run_false_withhold_by_type.py"
_spec = importlib.util.spec_from_file_location("run_false_withhold_by_type", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_summarize_difference():
    rows = [("constant", False)] * 8 + [("constant", True)] * 2
    rows += [("concept", True)] * 3 + [("concept", False)] * 1 + [("multihop", False)] * 4
    s = mod.summarize(rows)
    assert s["per_type"]["constant"]["rate"] == 0.2
    assert s["per_type"]["nonconstant"]["n"] == 8
    assert s["per_type"]["nonconstant"]["rate"] == 3 / 8
    assert s["per_type"]["concept"]["k"] == 3
    assert abs(s["rate_difference_nonconstant_minus_constant"] - (3 / 8 - 0.2)) < 1e-12
    assert s["enough_nonconstant"] is False


def test_summarize_empty():
    s = mod.summarize([])
    assert s["rate_difference_nonconstant_minus_constant"] is None


def test_answers_question_numeric():
    assert mod.answers_question({"answer": "8"}, "The value is 8.")
    assert not mod.answers_question({"answer": "8"}, "The value is 16.")
