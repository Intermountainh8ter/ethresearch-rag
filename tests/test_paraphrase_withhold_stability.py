import importlib.util
import random
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "evals" / "run_paraphrase_withhold_stability.py"
_spec = importlib.util.spec_from_file_location("run_paraphrase_withhold_stability", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_rewordings_keep_question_and_are_seeded():
    q = "What is the history serve window in EIP-2935?"
    a = mod.rewordings(q, random.Random(7))
    assert len(a) == 3
    assert all(q in r for r in a)
    assert a == mod.rewordings(q, random.Random(7))


def test_answers_question_numeric():
    assert mod.answers_question({"answer": "8"}, "The value is 8.")
    assert not mod.answers_question({"answer": "8"}, "The value is 16.")


def test_interval_fields():
    d = mod.interval(1, 10)
    assert d["rate"] == 0.1 and d["n"] == 10 and d["wilson_lo"] <= 0.1 <= d["wilson_hi"]
