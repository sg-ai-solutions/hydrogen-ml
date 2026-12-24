"""Tests of the DB6 (Jülich dynamic wind profile) readers, cleaning, trigger-level method, surface fit and recorded
curve parsing, on synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db6


def dynamic(hours=300.0, dt_s=5.0, breaks_h=((100.0, 2.0), (200.0, 2.0)), r=(0.15, 0.17), b=0.05,
            n0=1.40, dn_v_h=10e-6, seed=0):
    """A dynamic record: j follows a slow sine plus noise between ~0.1 and 2.5 A/cm2; U from the surface model with
    r rising linearly in time and n drifting by dn_v_h; breaks (start_h, length_h) cut out."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, hours * 3600.0, dt_s) / 3600.0
    keep = np.ones(t.size, bool)
    for a, n in breaks_h:
        keep &= ~((t > a) & (t < a + n))
    t = t[keep]
    j = 1.3 + 1.2 * np.sin(2 * np.pi * t / 0.37) * np.cos(2 * np.pi * t / 2.9) + rng.normal(0, 0.01, t.size)
    j = np.clip(j, 0.05, None)
    rr = r[0] + (r[1] - r[0]) * t / hours
    v = n0 + dn_v_h * t + rr * j + b * np.log10(j / db6.J_REF)
    return pd.DataFrame({"time_h": t, "voltage_V": v, "current_A": j * 17.64, "j_A_cm2": j})


def test_breaks_and_clean_drop_after_restart_and_bad_rows():
    df = dynamic()
    df.loc[10, "voltage_V"] = 0.0
    df.loc[20, "current_A"] = 0.0
    brk = db6.breaks(df["time_h"].to_numpy())
    assert len(brk) == 2
    assert brk["duration_h"].to_numpy() == pytest.approx([2.0, 2.0], abs=0.01)
    c, restarts = db6.clean(df, clean_after_h=8.0)
    assert restarts == pytest.approx([102.0, 202.0], abs=0.01)
    t = c["time_h"].to_numpy()
    assert not np.any((t >= 102.0) & (t <= 110.0))
    assert len(c) < len(df) - 2
    assert (c["voltage_V"] != 0).all() and (c["current_A"] > 0).all()
    assert db6.longest_break(df) == pytest.approx(100.0, abs=0.01)


def test_drop_after_last_break_keeps_rows_before_it():
    df = dynamic(breaks_h=((50.0, 1.0), (280.0, 1.0)))
    out = db6.drop_after_last_break(df, after_h=200.0)
    assert out["time_h"].max() == pytest.approx(280.0, abs=0.01)
    assert len(db6.drop_after_last_break(df, after_h=290.0)) == len(df)


def test_trigger_points_interpolate_crossing():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    j = np.array([0.0, 1.0, 0.0, 1.0])
    v = np.array([1.0, 2.0, 1.0, 2.0])
    tz, vz = db6.trigger_points(t, v, j, 0.5)
    assert tz == pytest.approx([0.5, 1.5, 2.5])
    assert vz == pytest.approx([1.5, 1.5, 1.5])


def test_trigger_rates_recover_known_drift():
    df = dynamic(r=(0.15, 0.15), dn_v_h=10e-6)  # constant r: every level drifts by 10 uV/h
    out = db6.trigger_rates(df, [0.5, 1.5, 2.2], fit_from_h=10.0)
    assert out["rate_uV_h"].to_numpy() == pytest.approx([10.0, 10.0, 10.0], abs=0.2)
    assert (out["n"] > 100).all()
    empty = db6.trigger_rates(df, [9.0], fit_from_h=0.0)
    assert empty["n"].iloc[0] == 0 and np.isnan(empty["rate_uV_h"].iloc[0])


def test_linear_rate_units_and_se():
    t = np.linspace(0, 100, 50)
    out = db6.linear_rate(t, 1.8 + 5e-6 * t)
    assert out["rate_uV_h"] == pytest.approx(5.0)
    assert out["se_uV_h"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(db6.linear_rate(t[:2], t[:2])["rate_uV_h"])


def test_make_nodes_skips_restarts_near_ends():
    t = np.linspace(10.0, 100.0, 50)
    assert db6.make_nodes(t, np.array([5.0, 10.4, 50.0, 99.8, 120.0])).tolist() == [10.0, 50.0, 100.0]


def test_surface_fit_recovers_parameters_and_rates():
    df = dynamic(r=(0.15, 0.17), b=0.05, dn_v_h=10e-6)
    nodes = np.array([0.0, 150.0, df["time_h"].max()])
    fit = db6.fit_surface(df["time_h"], df["voltage_V"], df["j_A_cm2"], nodes)
    assert fit["resid_sd_mV"] < 1e-6
    assert fit["r"][0] == pytest.approx(0.15, abs=1e-6)
    assert fit["r"][-1] == pytest.approx(0.15 + 0.02 * nodes[-1] / 300.0, abs=1e-6)
    assert fit["b"] == pytest.approx([0.05, 0.05, 0.05], abs=1e-6)
    rates = db6.surface_rates(fit, [0.5, 2.0])
    expected = 10.0 + 0.02 / 300.0 * np.array([0.5, 2.0]) * 1e6  # dn/dt + dr/dt * j, uV/h
    assert rates["rate_uV_h"].to_numpy() == pytest.approx(expected, rel=1e-4)
    v = db6.surface_voltage(fit, 1.0, 1e6)  # clipped to the window end
    assert np.isfinite(v)
    wfit = db6.fit_surface(df["time_h"], df["voltage_V"], df["j_A_cm2"], nodes, sigma_U=5e-4, sigma_I=0.03,
                           area_cm2=17.64)
    assert wfit["weighted"] and wfit["r"][0] == pytest.approx(0.15, abs=1e-6)


def test_zero_crossing():
    rates = pd.DataFrame({"j_A_cm2": [0.1, 0.2, 0.3], "rate_uV_h": [-10.0, 10.0, 20.0]})
    assert db6.zero_crossing(rates) == pytest.approx(0.15)
    assert np.isnan(db6.zero_crossing(pd.DataFrame({"j_A_cm2": [0.1, 0.2], "rate_uV_h": [1.0, 2.0]})))


def test_pem_recorded_curves_take_rising_part_and_tail_mean():
    rows = []
    t = 0.0
    for s, start in enumerate((0.0, 50000.0)):
        t = start
        for vset in (1.3, 1.5, 1.7, 1.5, 1.3):  # up then down
            for k in range(60):
                v = vset + (0.01 if k < 50 else 0.0)  # settles in the last 10 samples
                rows.append({"time_s": t, "time_h": t / 3600.0, "target_V": vset, "voltage_V": v,
                             "j_A_cm2": vset - 1.2, "current_A": 0.0, "temp_C": 80.0})
                t += 5.0
    curves = db6.pem_recorded_curves(pd.DataFrame(rows))
    assert curves.groupby("session").size().tolist() == [3, 3]
    assert curves["V_set"].tolist()[:3] == [1.3, 1.5, 1.7]
    assert curves["voltage_V"].to_numpy()[:3] == pytest.approx([1.3, 1.5, 1.7])


def test_awe_recorded_curves_drop_one_sample_spikes(tmp_path):
    t, v, i = [], [], []
    clock = 100.0
    for vset, n in ((1.50, 4), (1.70, 1), (1.65, 4), (1.80, 4)):  # 1.70 V is a one-sample spike
        for k in range(n):
            t.append(clock); v.append(vset); i.append(vset - 1.4)
            clock += 5.0
    p = tmp_path / "rec.csv"
    pd.DataFrame({"Timestamp / s": t, "Cell Voltage / V": v, "Current / A": i, "Unnamed: 3": np.nan}).to_csv(p, index=False)
    curves = db6.awe_recorded_curves(p, t0_s=100.0)
    assert curves["voltage_V"].tolist() == pytest.approx([1.50, 1.65, 1.80])
    assert curves["j_A_cm2"].tolist() == pytest.approx([0.02, 0.05, 0.08])
    assert curves["t_h"].iloc[0] == pytest.approx(0.0)


def test_compare_recorded_zero_for_exact_surface():
    df = dynamic(r=(0.15, 0.15), dn_v_h=0.0)
    nodes = np.array([0.0, df["time_h"].max()])
    fit = db6.fit_surface(df["time_h"], df["voltage_V"], df["j_A_cm2"], nodes)
    j = np.linspace(0.2, 2.4, 8)
    v = 1.40 + 0.15 * j + 0.05 * np.log10(j / db6.J_REF) - 0.004  # recorded 4 mV below
    curves = pd.DataFrame({"session": 0, "t_h": 50.0, "voltage_V": v, "j_A_cm2": j})
    out = db6.compare_recorded(curves, fit, 0.1, 2.5)
    assert out["rmse_mV"].iloc[0] == pytest.approx(4.0, abs=1e-3)
    assert out["offset_mV"].iloc[0] == pytest.approx(4.0, abs=1e-3)
    assert out["r_recorded_mohm_cm2"].iloc[0] == pytest.approx(150.0, abs=1e-3)
    assert bool(out["inside_fit"].iloc[0])


def test_readers_check_columns(tmp_path):
    p = tmp_path / db6.AWE_FILES["uninterrupted"]
    pd.DataFrame({"Timestamp / s": [10.0, 3610.0], "Cell Voltage / V": [1.8, 1.9], "Current / A": [0.5, 1.0]}).to_csv(p, index=False)
    a = db6.read_awe("uninterrupted", root=tmp_path)
    assert a["time_h"].tolist() == pytest.approx([0.0, 1.0])
    assert a["j_A_cm2"].tolist() == pytest.approx([0.1, 0.2])
    q = tmp_path / "PEM_dyn_wind_data.csv"
    pd.DataFrame({"Unix Timestamp / s": [0.0, 5.0]}).to_csv(q, index=False)
    with pytest.raises(ValueError):
        db6.read_pem(2, root=tmp_path)


def test_no_trigger_point_inside_a_recording_gap():
    t = np.r_[np.arange(0.0, 1.0, 0.1), np.arange(5.0, 6.0, 0.1)]  # nothing recorded between 0.9 and 5 h
    j = np.where(t < 1.0, 0.0, 1.0)
    tz, _ = db6.trigger_points(t, 1.0 + j, j, 0.5)
    assert len(tz) == 0
