import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "evals" / "run_meaning_reversal.py"
_spec = importlib.util.spec_from_file_location("run_meaning_reversal", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_reverse_flips_pairs_both_ways():
    assert mod.reverse("It MUST be set before block 5.") == "It may be set after block 5."
    assert mod.reverse("at least 8 items") == "at most 8 items"
    assert mod.reverse("at most 8 and Above 3") == "at least 8 and below 3"


def test_sentences_requires_signal_and_lexicon():
    text = ("The value must be at least 8 for every block here. "
            "The value must be large for every block here ok. "
            "There are 8 blocks in every single epoch here.")
    assert mod.sentences(text) == ["The value must be at least 8 for every block here."]


def test_interval_empty_and_counts():
    assert mod.interval(0, 0)["rate"] == 0.0
    assert mod.interval(1, 4)["rate"] == 0.25
