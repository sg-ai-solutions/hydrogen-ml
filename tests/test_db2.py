"""Tests of the DB2 (ripple deposit) readers, the four-parameter fit and the DB2 detector inputs, on synthetic
data only."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db2, transfer


def log_with_breaks(hours=60.0, dt_s=10.0, pauses=((10.0, 0.3), (30.0, 2.0)), v0=1.85, slope_v_h=1e-4):
    """A ~constant-current log sampled every dt_s with pauses (start_h, length_h) cut out of it."""
    t = np.arange(0.0, hours * 3600.0, dt_s) / 3600.0
    keep = np.ones(len(t), bool)
    for a, n in pauses:
        keep &= ~((t > a) & (t < a + n))
    t = t[keep]
    ts = pd.Timestamp("2024-10-24 21:11:00") + pd.to_timedelta(t * 3600.0, unit="s")
    df = pd.DataFrame({"timestamp": ts, "current_A": 2.0, "voltage_V": v0 + slope_v_h * t})
    df.insert(1, "time_h", t)
    return df


def test_read_continuous_checks_header_and_adds_time(tmp_path):
    p = tmp_path / "c.csv"
    pd.DataFrame({"timestamp": ["2024-10-24 21:11:00", "2024-10-24 21:11:01", "2024-10-24 22:11:00"],
                  "current_A": [2.0, 2.0, 2.0], "voltage_V": [1.8, 1.8, 1.9]}).to_csv(p, index=False)
    df = db2.read_continuous(p)
    assert df["time_h"].tolist() == pytest.approx([0.0, 1.0 / 3600.0, 1.0])
    pd.DataFrame({"t": [0], "V": [1.0]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        db2.read_continuous(p)


def test_breaks_and_kinds():
    brk = db2.breaks(log_with_breaks())
    assert len(brk) == 2
    assert brk["kind"].tolist() == ["logging pause", "characterisation"]
    assert brk["duration_h"].to_numpy() == pytest.approx([0.3, 2.0], abs=0.01)
    assert brk["event_id"].tolist() == [0, 1]


def test_hourly_drops_short_hours_and_reports_mv():
    log = log_with_breaks(dt_s=1.0, hours=6.0, pauses=((2.2, 0.6),))  # hour 2 keeps 0.4 h of samples
    h = db2.hourly(log)
    assert 2.5 not in h["time_h"].tolist()
    assert h["time_h"].tolist() == [0.5, 1.5, 3.5, 4.5, 5.5]
    assert h["V_mV"].iloc[0] == pytest.approx(1000.0 * (1.85 + 1e-4 * 0.5), abs=0.01)
    assert (h["rows"] >= db2.MIN_HOUR_ROWS).all()


def test_daily_series_baseline_and_rise():
    log = log_with_breaks(hours=240.0, dt_s=1.0, pauses=(), slope_v_h=1e-4)  # 1 Hz like the deposit; +0.1 mV/h
    d = db2.daily_series(log)
    assert list(d.columns) == ["block", "time_h", "dv_mV", "regime"]
    assert len(d) == 10
    base = d.attrs["baseline_mV"]
    assert base == pytest.approx(1000.0 * (1.85 + 1e-4 * 48.0), abs=0.05)  # median of the days before 100 h
    assert d["dv_mV"].iloc[-1] == pytest.approx(0.1 * (228.0 - 48.0), abs=0.1)


def iv_table():
    """Sweep 3.0 -> 0.01 A (31 set points, step_index 1-31), then holds at 3, 2, 1, 0.5 A with 0.01 A rests."""
    cur = np.r_[np.round(np.arange(3.0, 0.05, -0.1), 2), 0.01]
    rows = [(c, 1.5 + 0.12 * c, k + 1) for k, c in enumerate(cur)]
    k = len(rows)
    for a in db2.HOLD_CURRENTS_A:
        for j in range(1000):
            k += 1
            rows.append((a, 1.5 + 0.12 * a + (0.002 if j >= 800 else 0.0), k))
        for _ in range(600):
            k += 1
            rows.append((0.01, 1.3, k))
    return pd.DataFrame(rows, columns=["current_A", "voltage_V", "step_index"])


def test_sweep_holds_and_slope():
    iv = iv_table()
    s = db2.sweep(iv)
    assert len(s) == 31 and s["current_A"].is_monotonic_increasing
    assert db2.sweep_slope(s) == pytest.approx(0.12, abs=1e-9)
    h = db2.holds(iv)
    assert h["I_set_A"].tolist() == [3.0, 2.0, 1.0, 0.5]  # the 0.01 A rests are no holds
    assert (h["rows"] == 1000).all()
    assert h["V_mV"].to_numpy() == pytest.approx(1000.0 * (1.5 + 0.12 * h["I_set_A"].to_numpy() + 0.002))


def test_cycle_times_needs_seven_sessions():
    brk = pd.DataFrame({"time_h": [100.0 * k for k in range(1, 8)] + [550.0],
                        "kind": ["characterisation"] * 7 + ["logging pause"]})
    ct = db2.cycle_times(brk, 951.2)
    assert ct["cycle"].tolist() == list(db2.CYCLES)
    assert ct["time_h"].tolist() == [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 951.2]
    with pytest.raises(ValueError):
        db2.cycle_times(brk.iloc[1:], 951.2)


def test_fit_model_recovers_parameters_and_skips_step_31():
    i = np.r_[np.round(np.arange(3.0, 0.05, -0.1), 2), 0.24]  # step 31 glitched, as in PEM1 Initial
    v = db2.model_voltage(i, 0.11, 0.40, 2e-5, 20.0)
    v[-1] += 0.05
    s = pd.DataFrame({"current_A": i, "voltage_V": v, "step_index": np.arange(1, 32)}).sort_values("current_A")
    f = db2.fit_model(s)
    assert f["R_mem"] == pytest.approx(0.11, rel=1e-3)
    assert f["alpha"] == pytest.approx(0.40, rel=1e-3)
    assert f["i_0"] == pytest.approx(2e-5, rel=1e-2)
    assert f["RMSE"] < 1e-6


def test_db2_detector_table_and_labels():
    t = np.arange(0.5, 400.0, 1.0)
    hourly = pd.DataFrame({"time_h": t, "V_mV": 1850.0 + 0.05 * t, "I_A": 2.0, "rows": 3600})
    d = transfer.db2_detector_table(hourly)
    r = d["res_V_3_mV"].to_numpy()
    assert np.isnan(r[:5]).all()  # not enough history yet
    assert np.nanmax(np.abs(r)) < 1e-6  # a straight line is fully explained by the local trend
    brk = pd.DataFrame({"time_h": [200.2], "end_h": [202.0], "duration_h": [1.8], "kind": ["characterisation"],
                        "event_id": [0]})
    lab, ev = transfer.db2_labels(d, brk)
    inside = t[lab == 0]
    assert inside.min() == pytest.approx(199.5) and inside.max() == pytest.approx(226.5)  # 1 h before, 24 h after the first row after the stop
    assert (lab[(t < 199.0) | (t > 227.0)] == -1).all()
    assert {"win_a", "win_b"} <= set(ev.columns)
