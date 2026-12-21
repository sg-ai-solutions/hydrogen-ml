"""Tests for hydrogen_ml.db5 on small synthetic archives and windows (no DB5 file needed)."""

import io

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db5


def _xlsx_bytes(df, header=False):
    b = io.BytesIO()
    df.to_excel(b, header=header, index=False)
    return b.getvalue()


def _window(current, n=None, seed=0):
    rng = np.random.default_rng(seed)
    current = np.asarray(current, float)
    d = pd.DataFrame(rng.normal(1000.0, 5.0, (len(current), len(db5.COLUMNS))).round(), columns=db5.COLUMNS)
    d["current"] = current
    return d


def _write_7z(path, files):
    py7zr = pytest.importorskip("py7zr")
    with py7zr.SevenZipFile(path, "w") as z:
        for name, b in files.items():
            z.writestr(b, name)


def test_parse_name():
    assert db5.parse_name("sensor measurement/faulty state 10.xls") == ("faulty", 10)
    assert db5.parse_name("sensor measurement/normal state 3.xls") == ("normal", 3)
    assert db5.parse_name("sensor measurement/sensor information in excel file.docx") is None


def test_read_windows_from_archive(tmp_path):
    # the reader goes by content, so an .xlsx body under an .xls name stands in for the old format
    a = _window([106.0] * 5)
    b = _window([0.0, 0.0, 50.0])
    p = tmp_path / "sensor measurement.7z"
    _write_7z(p, {"sensor measurement/unknown state 2.xls": _xlsx_bytes(b),
                  "sensor measurement/normal state 1.xls": _xlsx_bytes(a),
                  "sensor measurement/notes.docx": b"not a window"})
    w = db5.read_windows(p)
    assert list(w) == [("normal", 1), ("unknown", 2)]  # class order, then number
    assert list(w[("normal", 1)].columns) == list(db5.COLUMNS)
    assert w[("unknown", 2)]["current"].tolist() == [0.0, 0.0, 50.0]


def test_read_windows_rejects_wrong_width(tmp_path):
    p = tmp_path / "s.7z"
    _write_7z(p, {"x/faulty state 1.xls": _xlsx_bytes(pd.DataFrame(np.ones((3, 19))))})
    with pytest.raises(ValueError, match="19 columns"):
        db5.read_windows(p)


def test_read_authors_results(tmp_path):
    rows = [["1st principal direction"] + [None] * 3, [None] * 4, ["normal state features"] + [None] * 3,
            [0.1, 0.2, 0.3, None], [0.4, 0.5, 0.6, None], ["faulty state features"] + [None] * 3,
            [0.7, 0.7, None, None], [0.8, 0.8, None, None]]
    p = tmp_path / "r.7z"
    _write_7z(p, {"diagnostic results/Results.xlsx": _xlsx_bytes(pd.DataFrame(rows))})
    r = db5.read_authors_results(p)
    assert r.to_dict("records") == [
        {"direction": "1st", "cls": "normal", "cases": 3, "duplicate_cases": 0},
        {"direction": "1st", "cls": "faulty", "cases": 2, "duplicate_cases": 1}]


def test_find_duplicates_keeps_lower_number():
    a = _window([106.0] * 4, seed=1)
    w = {("normal", 1): a, ("normal", 2): _window([106.0] * 4, seed=2), ("normal", 7): a.copy(),
         ("unknown", 1): _window([0.0] * 4, seed=3)}
    assert db5.find_duplicates(w) == [(("normal", 1), ("normal", 7))]


def test_current_features():
    f = db5.current_features([0.0, 0.0, 100.0, 100.0, 1.0])
    assert f["I_zero_share"] == pytest.approx(0.6)  # 0, 0 and 1 A count as off
    assert f["I_steps_per_100"] == pytest.approx(40.0)  # two steps of 100 and 99 A in 5 samples
    assert f["I_max_step"] == 100.0 and f["I_min"] == 0.0 and f["I_max"] == 100.0


def test_window_table_and_feature_sets():
    w = {("normal", 1): _window([106.0] * 6), ("faulty", 1): _window([0.0] * 6), ("faulty", 2): _window([0.0] * 6)}
    w[("faulty", 2)] = w[("faulty", 1)].copy()
    t = db5.window_table(w)
    assert t["copy"].tolist() == [False, False, True]
    s = db5.feature_sets(t)
    assert set(s["load current only"]) == {"I_mean", "I_std", "I_min", "I_max", "I_zero_share", "I_steps_per_100", "I_max_step"}
    assert len(s["all 20 sensors"]) == 40 and len(s["sensors not set by the load"]) == 32
    assert not any(c.startswith(("current_", "anode_flow_", "cathode_air_flow_", "cathode_stoich_"))
                   for c in s["sensors not set by the load"])


def test_task_labels():
    cls = ["normal", "unknown", "faulty", "unknown"]
    m, y = db5.task_labels(cls, "faulty vs unknown")
    assert m.tolist() == [False, True, True, True] and y.tolist() == ["unknown", "faulty", "unknown"]
    m, y = db5.task_labels(cls, "healthy vs faulty")
    assert m.all() and y.tolist() == ["healthy", "healthy", "faulty", "healthy"]
    with pytest.raises(ValueError):
        db5.task_labels(cls, "other")


def test_evaluate_separable_and_in_sample():
    rng = np.random.default_rng(0)
    t = pd.DataFrame({"cls": ["normal"] * 10 + ["faulty"] * 10,
                      "x": np.r_[rng.normal(100, 1, 10), rng.normal(0, 1, 10)], "noise": rng.normal(0, 1, 20)})
    r = db5.evaluate(t, "normal vs faulty", ["x"], "one threshold")
    assert r["accuracy"] == 1.0 and r["recall_faulty"] == 1.0 and r["n"] == 20
    # pure noise: leave-one-out near chance, in-sample forest perfect (the in-sample trap)
    loo = db5.evaluate(t, "normal vs faulty", ["noise"], "random forest")
    ins = db5.evaluate(t, "normal vs faulty", ["noise"], "random forest", in_sample=True)
    assert ins["accuracy"] == 1.0 and loo["accuracy"] < 0.8


def test_confound_table_shape():
    rng = np.random.default_rng(1)
    t = pd.DataFrame({"cls": ["normal"] * 6 + ["unknown"] * 6 + ["faulty"] * 6, "a": rng.normal(0, 1, 18),
                      "b": rng.normal(0, 1, 18)})
    df = db5.confound_table(t, sets={"a": ["a"], "a and b": ["a", "b"]}, models=("one threshold",))
    assert len(df) == len(db5.TASKS) * 2
    assert {"recall_normal", "recall_unknown", "recall_faulty", "recall_healthy"} <= set(df.columns)
