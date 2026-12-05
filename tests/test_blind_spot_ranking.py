import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "run_blind_spot_ranking", Path(__file__).resolve().parents[1] / "evals" / "run_blind_spot_ranking.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def leaf(k, n, lo):
    return {"k": k, "n": n, "rate": k / n, "wilson_lo": lo, "wilson_hi": 1.0}


def test_pointer():
    assert mod.pointer({"a": {"b": 3}}, "/a/b") == 3


def test_rank_orders_and_counts(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"x": leaf(9, 10, 0.6)}))
    (tmp_path / "b.json").write_text(json.dumps({"y": leaf(1, 10, 0.02)}))
    (tmp_path / "c.json").write_text(json.dumps({"z": leaf(3, 3, 0.4)}))
    src = [("lo", "b.json", "/y"), ("hi", "a.json", "/x"), ("tiny", "c.json", "/z")]
    r = mod.rank(tmp_path, src)["ranking"]
    assert [x["name"] for x in r["rows"]] == ["tiny", "hi", "lo"]
    assert r["n_wilson_lo_at_least_0_5"] == 1 and r["names_wilson_lo_at_least_0_5"] == ["hi"]
    assert r["rows"][0]["evaluable"] is False and r["rows"][1]["evaluable"] is False
    assert [x["rank"] for x in r["rows"]] == [1, 2, 3]


def test_real_results_load():
    r = mod.rank(Path(mod.ROOT) / "results")["ranking"]
    assert r["n_blind_spots"] == len(mod.SOURCES)
