import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "evals" / "run_false_withhold_by_cause.py"
_spec = importlib.util.spec_from_file_location("run_false_withhold_by_cause", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_issue_type_mapping():
    assert mod.issue_type("answer relevance 0.05 below minimum") == "relevance"
    assert mod.issue_type("unsupported claim '16' not found") == "unsupported_claim"
    assert mod.issue_type("uncited sentence") == "uncited"
    assert mod.issue_type("something else") == "other"


def test_cause_of_uses_first_issue():
    assert mod.cause_of(["uncited x", "answer relevance y"]) == "uncited"
    assert mod.cause_of([]) == "other"


def test_summarize_shares():
    s = mod.summarize(["relevance"] * 9 + ["citation"], 100)
    assert s["by_cause"]["relevance"]["share"] == 0.9
    assert s["enough_false_withholds"] is True
    assert mod.summarize([], 5)["by_cause"]["relevance"]["share"] is None


def test_answers_question_numeric():
    assert mod.answers_question({"answer": "8"}, "The value is 8.")
    assert not mod.answers_question({"answer": "8"}, "The value is 16.")
