"""Tests of the DB7 phase segmentation and of the DB1 -> DB7 transfer, on synthetic data only."""

import numpy as np
import pandas as pd

from hydrogen_ml import db7, transfer

POL_SET_POINTS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60,
                  0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00, 2.20, 2.40,
                  2.60, 2.80, 3.00, 3.20, 3.40, 3.60]


class Recorder:
    """Builds a DB7-like table: time (s), voltage, current, and EIS rows (freq > 0) when asked."""

    def __init__(self, dt=1.0):
        self.dt, self.t, self.rows = dt, 0.0, []

    def hold(self, j, seconds, v=None):
        v = 1.45 + 0.25 * j if v is None else v
        for _ in range(int(round(seconds / self.dt))):
            self.rows.append((self.t, v, j, 0.0, 0.0, 0.0))
            self.t += self.dt

    def eis(self, j, hfr_ohm=0.04, n=20):
        for k, f in enumerate(np.geomspace(10001, 100, n)):
            # -Im < 0 at the highest frequencies (inductive), > 0 below; crossing between points 4 and 5
            im = -0.004 + 0.001 * k
            self.rows.append((self.t, 1.45 + 0.25 * j, j, f, hfr_ohm + 0.0002 * (k - 4), im))
            self.t += 0.5

    def frame(self):
        df = pd.DataFrame(self.rows, columns=db7.COLUMNS)
        for c in db7.FLOAT32:
            df[c] = df[c].astype("float32")
        df.insert(1, "time_h", df["time_s"] / 3600.0)
        return df


def characterisation(rec):
    for _ in range(3):
        for j in POL_SET_POINTS:
            rec.hold(j, 30)
        for j in (3.5, 2.75, 2.25, 1.75, 1.25, 0.75, 0.25):  # ramp down, 5 s per step
            rec.hold(j, 5)
    for j in (0.1, 0.5, 1.0, 1.5, 2.0, 3.0):
        rec.hold(j, 30)
        rec.eis(j)


def synthetic_block():
    rec = Recorder()
    rec.t = 14 * 3600.0  # after the 13 h conditioning
    for k in range(60):  # one hour of AST: 3.6 A/cm2 against a lower level, one minute each
        rec.hold(3.6 if k % 2 == 0 else (0.0, 0.9, 1.8, 2.7)[(k // 2) % 4], 60)
    characterisation(rec)
    rec.hold(0.0, 3600)  # open circuit
    characterisation(rec)
    for k in range(20):
        rec.hold(3.6 if k % 2 == 0 else 1.8, 60)
    return rec.frame()


def test_current_steps_drop_ramps_and_use_the_last_10_s():
    rec = Recorder(dt=0.5)
    rec.hold(1.0, 30, v=1.70)
    rec.hold(1.37, 0.5)  # one ramp row
    rec.hold(2.0, 20, v=1.90)
    rec.rows[-1] = rec.rows[-1][:1] + (1.95,) + rec.rows[-1][2:]  # a last-row spike does not move the median
    st = db7.current_steps(rec.frame())
    assert list(st["j_set"]) == [1.0, 2.0]
    assert abs(st["V_end"].iloc[0] - 1.70) < 1e-6 and abs(st["V_end"].iloc[1] - 1.90) < 1e-6


def test_label_steps_finds_curves_sets_ocv_and_ast():
    lab = db7.label_steps(db7.current_steps(synthetic_block()))
    assert lab["curve"].max() + 1 == 6
    assert (lab["phase"] == "ocv").sum() == 1
    assert (lab["phase"] == "eis_series").sum() == 12
    assert (lab["phase"] == "ast").sum() == 80
    cv = db7.polarisation_curves(lab)
    assert cv.groupby("curve").size().eq(38).all()
    ci = db7.curve_indicators(cv)
    assert sorted(ci["set_in_block"].unique()) == [1, 2]
    assert ci.groupby("set_in_block")["position"].apply(list).tolist() == [[1, 2, 3], [1, 2, 3]]
    assert set(["V_1", "V_2", "V_3"]) <= set(ci.columns)


def test_hfr_is_the_real_part_where_minus_im_turns_positive():
    rec = Recorder()
    rec.hold(1.0, 10)
    rec.eis(1.0, hfr_ohm=0.04)
    sp = db7.hfr_spectra(rec.frame())
    assert len(sp) == 1
    # crossing at k = 4 exactly (-Im = 0 there): Re = 0.04 Ohm -> 0.04 * 4 cm2 * 1000 = 160 mOhm cm2
    assert abs(sp["hfr_mohm_cm2"].iloc[0] - 160.0) < 0.5


def test_trend_residuals_remove_a_fast_drift_that_the_median_keeps():
    t = np.arange(0, 1000, 8.0)
    d = pd.DataFrame({"time_h": t, "V_1_mV": 0.2 * t, "V_3_mV": 0.2 * t, "HFR_1_mohm_cm2": 0.05 * t})
    med = transfer.trailing_residuals(d)
    trend = transfer.trend_residuals(d)
    late = t > 300
    assert np.allclose(trend.loc[late, "res_V_3_mV"], 0.0, atol=1e-6)
    # a trailing 100 h median lags by about half its window: 0.2 mV/h x ~50 h
    assert 8.0 < med.loc[late, "res_V_3_mV"].mean() < 12.0


def _cell(drift_mV_h, noise_mV, seed, hours=3000.0):
    rng = np.random.default_rng(seed)
    t = np.arange(150.0, hours, 8.0)
    return pd.DataFrame({"time_h": t,
                         "V_1_mV": 1700 + 0.5 * drift_mV_h * t + rng.normal(0, noise_mV, len(t)),
                         "V_3_mV": 2000 + drift_mV_h * t + rng.normal(0, noise_mV, len(t)),
                         "HFR_1_mohm_cm2": 130 + 0.02 * drift_mV_h * t + rng.normal(0, noise_mV / 5, len(t))})


def test_frozen_detector_floods_a_noisier_cell_and_recalibration_fixes_it():
    src = transfer.trend_residuals(_cell(0.005, 1.0, 0))
    tgt = transfer.trend_residuals(_cell(0.2, 4.0, 1, hours=1400.0))
    l_src, l_tgt = np.full(len(src), -1), np.full(len(tgt), -1)
    det_src = transfer.fit_detector(src, l_src, (150.0, 2300.0))
    det_tgt = transfer.fit_detector(tgt, l_tgt, (0.0, 450.0))
    late = tgt["time_h"].to_numpy() >= 450
    frozen = transfer.apply_detector(det_src, tgt[late], l_tgt[late], "frozen")
    recal = transfer.apply_detector(det_tgt, tgt[late], l_tgt[late], "recal")
    assert frozen["alarm"].mean() > 0.5
    assert recal["alarm"].mean() < 0.1


def test_kalman_fixed_keeps_the_given_noise():
    k = transfer.KalmanFixed([1.0, 2.0, 3.0]).fit(np.arange(0, 500, 50.0), np.arange(10) * 2.0)
    assert np.allclose(k.params, [1.0, 2.0, 3.0])
    q = k.predict([600.0])
    assert q.shape == (1, 7) and np.all(np.diff(q[0]) > 0)


def test_db7_health_series_one_point_per_block_from_zero():
    rows = []
    for b in range(1, 6):
        for s in (1, 2):
            for p in (1, 2, 3):
                rows.append({"time_h": 50 * b + 4 * (s - 1) + p, "block": b, "set_in_block": s, "position": p,
                             "V_3_mV": 2000 + 10 * b + p - 5 * (s - 1)})
    ser = transfer.db7_health_series(pd.DataFrame(rows), baseline_h=200.0)
    assert list(ser["block"]) == [1, 2, 3, 4, 5]
    assert ser["dv_mV"].iloc[1] == 0.0  # median of blocks 1-3 (times < 200 h)
    assert np.allclose(np.diff(ser["dv_mV"]), 10.0)
