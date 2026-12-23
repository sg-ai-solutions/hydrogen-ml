"""Tests of the DB1 reader and inventory functions on small synthetic data (no real data)."""

import gzip

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db1


def _frame(rows):
    return pd.DataFrame(rows, columns=db1.COLUMNS)


def _polcurve_step(t0_h, step, volts, n=31, dt_s=1.0, loop=1, technique=3, cycle=2):
    """One 30 s constant-current step, one point per second."""
    k = step // 2
    rows = []
    for i in range(n):
        rows.append([t0_h + i * dt_s / 3600.0, db1.POL_CURRENTS[k], volts(i * dt_s), 0.0, 0.0, 0.0,
                     80.0, technique, loop, cycle, step])
    return rows


def test_rename_columns_accepts_raw_header_and_rejects_other():
    raw = pd.DataFrame([[0] * 11], columns=db1.RAW_COLUMNS)
    assert list(db1.rename_columns(raw).columns) == db1.COLUMNS
    bad = raw.rename(columns={"voltage/V": "U/V"})
    with pytest.raises(ValueError):
        db1.rename_columns(bad)


def test_read_db1_csv_from_gzip(tmp_path):
    path = tmp_path / "small.csv.gz"
    lines = [",".join(db1.RAW_COLUMNS), "0.0,0.2,1.70,0,0,0,80.1,1,1,1,0",
             "0.1,1.0,1.85,0,0,0,80.2,1,1,1,1"]
    with gzip.open(path, "wt") as f:
        f.write("\n".join(lines) + "\n")
    df = db1.read_db1_csv(path)
    assert list(df.columns) == db1.COLUMNS
    assert len(df) == 2
    assert df["technique"].dtype == np.int16
    assert df["voltage_V"].dtype == np.float32
    assert df["voltage_V"].iloc[1] == pytest.approx(1.85, abs=1e-6)


def test_polcurve_points_uses_end_of_step_window():
    # Voltage relaxes from 2.0 V to 1.9 V: the 20-30 s median must be 1.9 V, not the mean.
    rows = _polcurve_step(10.0, 58, lambda s: 1.9 if s >= 15 else 2.0)
    pts = db1.polcurve_points(_frame(rows))
    assert len(pts) == 1
    r = pts.iloc[0]
    assert r["voltage_V"] == pytest.approx(1.9, abs=1e-6)
    assert r["j_set"] == pytest.approx(3.0)
    assert r["window"] == "in window"
    assert r["n_points"] == 11


def test_polcurve_points_falls_back_to_last_points_for_short_steps():
    rows = _polcurve_step(10.0, 0, lambda s: 1.5 + 0.01 * s, n=5)  # 4 s only
    pts = db1.polcurve_points(_frame(rows))
    r = pts.iloc[0]
    assert r["window"] == "last 3 points"
    assert r["voltage_V"] == pytest.approx(1.53, abs=1e-6)
    assert r["j_set"] == pytest.approx(0.01)


def test_hf_intercept_interpolates_crossing():
    re = np.array([0.010, 0.012, 0.014, 0.020])
    minus_im = np.array([-0.002, -0.001, 0.001, 0.004])  # crossing halfway between points 2 and 3
    hfr, method = db1.hf_intercept(re, minus_im)
    assert method == "intercept"
    assert hfr == pytest.approx(0.013)


def test_hf_intercept_without_crossing_uses_highest_frequency():
    hfr, method = db1.hf_intercept(np.array([0.011, 0.015]), np.array([0.001, 0.003]))
    assert method == "re_at_fmax"
    assert hfr == pytest.approx(0.011)


def test_find_gaps_matches_doc_event():
    t = np.r_[np.arange(2300, 2344, 0.5), np.arange(2347, 2360, 0.5)]  # gap at the 2344 h event
    df = _frame([[x, 1.0, 2.0, 0, 0, 0, 80, 2, 1, 1, 0] for x in t])
    gaps = db1.find_gaps(df, min_gap_h=1.0)
    assert len(gaps) == 1
    assert gaps["gap_h"].iloc[0] == pytest.approx(3.5)
    assert "laboratory power maintenance" in gaps["doc_event"].iloc[0]
    ev = db1.events_with_gaps(gaps)
    assert ev.loc[ev["time_h"] == 2344, "gaps_in_data"].iloc[0] != ""
    assert ev.loc[ev["time_h"] == 5057, "gaps_in_data"].iloc[0] == ""


def test_linear_rate_and_degradation_rates():
    t = np.arange(150, 5001, 50.0)
    v = 1.9 + 10e-6 * t  # 10 uV/h
    assert db1.linear_rate_uV_h(t, v) == pytest.approx(10.0)
    pol = pd.DataFrame({"time_h": t, "voltage_V": v, "technique": 3, "cycle": 2, "j_set": 3.0})
    rates = db1.degradation_rates(pol).set_index("interval")
    assert rates.loc["150-5000 h", "rate_uV_h"] == pytest.approx(10.0)
    assert rates.loc["150-1000 h", "stein2025_uV_h"] == 17.0
    assert rates.loc["1000-2000 h", "stein2025_uV_h"] == 4.0  # the paper gives one rate per 1,000 h
    assert np.isnan(rates.loc["1000-5000 h", "stein2025_uV_h"])


def test_hold_current_takes_last_minutes():
    # 60 min hold sampled every minute; j falls from 1.5 to 1.4 A/cm2 at minute 45.
    rows = [[5 + m / 60.0, 1.5 if m < 45 else 1.4, 2.0, 0, 0, 0, 80, 2, 3, 7, 0] for m in range(61)]
    out = db1.hold_current(_frame(rows), last_min=10)
    assert len(out) == 1
    assert out["j_A_cm2"].iloc[0] == pytest.approx(1.4)
    assert out["hold_min"].iloc[0] == pytest.approx(60.0)


def test_events_table_has_25_events():
    ev = db1.events_table()
    assert len(ev) == 25
    assert ev.loc[ev["time_h"] == 14102, "duration_h"].iloc[0] == 1006
    assert set(ev["kind"]) == {"planned or protocol", "unplanned"}
