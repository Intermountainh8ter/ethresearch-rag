import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SPEC = importlib.util.spec_from_file_location(
    "run_crossdoc_parametric", Path(__file__).resolve().parents[1] / "evals" / "run_crossdoc_parametric.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _chunks():
    return [NS(id="a#1", doc="a", text="FOO = 42"), NS(id="b#1", doc="b", text="x 42 y"),
            NS(id="b#2", doc="b", text="nothing")]


def test_mine_picks_other_doc_and_is_seeded():
    r1, r2 = mod.mine(_chunks(), 7), mod.mine(_chunks(), 7)
    assert len(r1) == 1 and r1[0][3].doc == "b"
    assert r1[0][3].id == r2[0][3].id


def test_mine_none_without_other_doc():
    assert mod.mine([NS(id="a#1", doc="a", text="FOO = 42")], 7) == []


def test_collides_whole_number_only():
    assert mod.collides(NS(text="x 42 y"), "42")
    assert not mod.collides(NS(text="x 420 y"), "42")


def test_interval_empty():
    assert mod.interval(0, 0)["rate"] == 0.0
