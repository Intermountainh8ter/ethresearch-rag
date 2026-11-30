import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "evals" / "run_threshold_transfer_halves.py"
_spec = importlib.util.spec_from_file_location("run_threshold_transfer_halves", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_half_of_is_deterministic_binary():
    assert mod.half_of("eip-1559") in (0, 1)
    assert mod.half_of("eip-1559") == mod.half_of("eip-1559")


def test_both_halves_nonempty_on_many_docs():
    assert {mod.half_of(f"eip-{n}") for n in range(50)} == {0, 1}


def test_answers_question_numeric():
    assert mod.answers_question({"answer": "8"}, "The value is 8.")
    assert not mod.answers_question({"answer": "8"}, "The value is 16.")
