"""Unseen-cell transfer: DB1 models moved to DB7 and DB2 PEM2.

DB1 and DB7 share one kind of record: a polarisation curve every ~8 h in a block of six curves every ~50 h,
with impedance next to it. The detector and the forecast are therefore moved at the curve level, on
quantities with the same units on both cells: cell voltage at 1 and 3 A/cm2 (mV) and HFR at 1 A/cm2
(mOhm cm2). The DB1 hold-level detector of `db1_detect` cannot be moved as it is: DB7 has no constant-voltage holds
and no temperature column.

Detector: robust z-score on trailing residuals (value minus the median of the previous 100 h), fitted on DB1
healthy curves (150-2,300 h, as in `db1_detect`). On DB7 it runs either frozen (DB1 centre, scale and threshold) or
re-calibrated on DB7's own first `calib_h` hours.
A second residual, the value minus a line fitted to the previous 150 h (`trend_residuals`), was added after the first
one had flagged nearly every normal DB7 curve. It was chosen with knowledge of the test cell, so its results are
optimistic.

Forecast: the `db1_rul` protocol on one point per DB7 block (the third curve of the first set, like DB1's
technique 3, cycle 2), with models fitted on DB7's own past only, plus two DB1 transfers: the Kalman filter
with the noise variances estimated on DB1, and quantile boosting trained on DB1 only.

DB2 PEM2 has only a ~1 Hz voltage log between its nine IV files: the detector runs on hourly medians of
the voltage alone (against a DB1 detector refitted on V at 3 A/cm2 alone) and the forecast on one point per
24 h, with the same models (see the DB2 block at the end).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import db1_rul as rul
from .db1_detect import FIT_WINDOW_H, ResidualZ, add_windows, label_rows, typed_events
from .db1 import events_table

CURVE_FEATURES = ("V_1_mV", "V_3_mV", "HFR_1_mohm_cm2")
DB1_TRANSITION_H = (13608.0, 15136.0)
DB1_TEST_END_H = DB1_TRANSITION_H[0]
RESIDUAL_WINDOW_H = 100.0
TREND_WINDOW_H = 150.0  # three blocks of six curves
CALIB_H = 300.0  # DB7 hours given to the re-calibrated detector and the shortest forecast history
DB7_HORIZONS_H = (50, 100, 200, 500)
DB7_BASELINE_H = 200.0
HFR_MATCH_H = 2.0  # an EIS series belongs to the curve set that ended at most 2 h before it

# Located from the data: the AST voltage after the open-circuit hour of these blocks is
# 61 and 38 mV lower than before it (median of the other blocks -5 mV); Woelke et al. 2025 report
# voltage drops from test interruptions "near 875 h and 1350 h". The step at 711 h is in no document.
DB7_EVENTS = pd.DataFrame({
    "time_h": [711.02, 861.01, 1361.02],
    "end_h": [712.02, 862.01, 1362.02],
    "event": ["undocumented voltage step (+13 mV)", "test interruption", "test interruption"],
    "kind": ["undocumented", "unplanned", "unplanned"],
    "event_id": [0, 1, 2],
})


# ------------------------------------------------------------------ common curve tables


def db1_curve_table(curves_ind: pd.DataFrame, break_in_h: float = 150.0) -> pd.DataFrame:
    """DB1 clean curves (use == True) after break-in and outside the 13,608-15,136 h transition.

    V_3 is the temperature-corrected value (V_3_Tc); V_1 and HFR_1 are as measured (curves with
    off-temperature operation are already out through `use`).
    """
    c = curves_ind[curves_ind["use"] & (curves_ind["time_h"] >= break_in_h)].copy()
    tr = (c["time_h"] >= DB1_TRANSITION_H[0]) & (c["time_h"] < DB1_TRANSITION_H[1])
    c = c[~tr]
    out = pd.DataFrame({
        "time_h": c["time_h"].to_numpy(float),
        "V_1_mV": c["V_1"].to_numpy(float) * 1000,
        "V_3_mV": c["V_3_Tc"].to_numpy(float) * 1000,
        "HFR_1_mohm_cm2": c["HFR_1_mohm_cm2"].to_numpy(float),
    })
    return out.sort_values("time_h").reset_index(drop=True)


def db7_curve_table(indicators: pd.DataFrame, spectra: pd.DataFrame, labelled: pd.DataFrame) -> pd.DataFrame:
    """DB7 curves with V_1, V_3 (mV) and the HFR at 1 A/cm2 of the EIS series that follows their set.

    indicators: db7.curve_indicators; spectra: db7.hfr_spectra; labelled: db7.label_steps (for the end of
    each set). Only full spectra (down to < 1 Hz) at 1 A/cm2 are used.
    """
    full = spectra[(spectra["f_min_Hz"] < 1.0) & ((spectra["j_A_cm2"] - 1.0).abs() < 0.2)]
    full = full.dropna(subset=["hfr_mohm_cm2"])
    set_end = labelled[labelled["curve_set"] >= 0].groupby("curve_set")["t1_h"].max()
    hfr = {}
    for s, t_end in set_end.items():
        m = full[(full["t_h"] >= t_end) & (full["t_h"] <= t_end + HFR_MATCH_H)]
        hfr[s] = float(m["hfr_mohm_cm2"].iloc[0]) if len(m) else np.nan
    out = pd.DataFrame({
        "time_h": indicators["curve_t_h"].to_numpy(float),
        "block": indicators["block"].to_numpy(int),
        "set_in_block": indicators["set_in_block"].to_numpy(int),
        "position": indicators["position"].to_numpy(int),
        "V_1_mV": indicators["V_1"].to_numpy(float) * 1000,
        "V_3_mV": indicators["V_3"].to_numpy(float) * 1000,
        "HFR_1_mohm_cm2": indicators["curve_set"].map(hfr).to_numpy(float),
    })
    return out.sort_values("time_h").reset_index(drop=True)


def trailing_residuals(d: pd.DataFrame, cols=CURVE_FEATURES, window_h: float = RESIDUAL_WINDOW_H,
                       min_points: int = 5) -> pd.DataFrame:
    """Each column minus its median over the previous window_h hours (current point excluded), as in `db1_detect`."""
    idx = pd.to_datetime(d["time_h"].to_numpy() * 3600.0, unit="s")
    out = d.copy()
    for c in cols:
        s = pd.Series(d[c].to_numpy(float), index=idx)
        base = s.rolling(f"{int(window_h * 3600)}s", closed="left", min_periods=min_points).median().to_numpy()
        out[f"res_{c}"] = d[c].to_numpy(float) - base
    return out


def trend_residuals(d: pd.DataFrame, cols=CURVE_FEATURES, window_h: float = TREND_WINDOW_H,
                    min_points: int = 5) -> pd.DataFrame:
    """Each column minus the straight line fitted to its previous window_h hours, extrapolated to the point.

    A trailing median lags a fast drift by about half its window (DB7 rises ~0.2 mV/h, DB1 ~0.005 mV/h), so
    its residuals carry the drift rate; the local line removes it.
    """
    t = d["time_h"].to_numpy(float)
    out = d.copy()
    for c in cols:
        y = d[c].to_numpy(float)
        pred = np.full(len(t), np.nan)
        for i in range(len(t)):
            m = (t < t[i]) & (t >= t[i] - window_h) & np.isfinite(y)
            if m.sum() >= min_points:
                pred[i] = np.polyfit(t[m] - t[i], y[m], 1)[1]
        out[f"res_{c}"] = y - pred
    return out


RESIDUALS = {"median": trailing_residuals, "trend": trend_residuals}


def db1_curve_labels(db1: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Event id per DB1 curve (-1 = normal), with the `db1_detect` event windows."""
    ev = add_windows(typed_events(events_table()), db1["time_h"].to_numpy(float))
    return label_rows(db1["time_h"].to_numpy(float), ev), ev


def db7_labels(db7: pd.DataFrame, events: pd.DataFrame = DB7_EVENTS) -> tuple[np.ndarray, pd.DataFrame]:
    ev = add_windows(events.copy(), db7["time_h"].to_numpy(float))
    return label_rows(db7["time_h"].to_numpy(float), ev), ev


# ------------------------------------------------------------------ detector transfer


def _x(d: pd.DataFrame, cols=CURVE_FEATURES) -> np.ndarray:
    return d[[f"res_{c}" for c in cols]].to_numpy(float)


def fit_detector(d: pd.DataFrame, labels: np.ndarray, window: tuple, q: float = 0.99, cols=CURVE_FEATURES):
    """ResidualZ fitted on normal rows inside window; threshold = q-quantile of its own training scores. With few
    training rows (28 curves on DB7) the 99 % quantile is almost the largest training score."""
    X = _x(d, cols)
    t = d["time_h"].to_numpy(float)
    tr = np.isfinite(X).all(axis=1) & (labels < 0) & (t >= window[0]) & (t < window[1])
    det = ResidualZ().fit(X[tr])
    det.threshold = float(np.quantile(det.score(X[tr]), q))
    det.n_train = int(tr.sum())
    det.window = window
    return det


def apply_detector(det, d: pd.DataFrame, labels: np.ndarray, name: str, cols=CURVE_FEATURES) -> pd.DataFrame:
    X = _x(d, cols)
    ok = np.isfinite(X).all(axis=1)
    s = det.score(X[ok])
    contrib = det.contributions(X[ok])
    return pd.DataFrame({"time_h": d["time_h"].to_numpy(float)[ok], "event_id": labels[ok], "score": s,
                         "threshold": det.threshold, "ratio": s / det.threshold, "alarm": s > det.threshold,
                         "root_variable": np.array(cols)[np.argmax(contrib, axis=1)], "detector": name})


def transfer_runs(db1: pd.DataFrame, lab1: np.ndarray, db7: pd.DataFrame, lab7: np.ndarray, q: float = 0.99,
                  calib_h: float = CALIB_H, cols=CURVE_FEATURES) -> dict:
    """Three runs: DB1 test (frozen, 2,300-13,608 h), DB7 with the frozen DB1 detector, DB7 re-calibrated."""
    det1 = fit_detector(db1, lab1, FIT_WINDOW_H, q, cols)
    t7 = db7["time_h"].to_numpy(float)
    det7 = fit_detector(db7, lab7, (0.0, calib_h), q, cols)
    test1 = (db1["time_h"] >= FIT_WINDOW_H[1]) & (db1["time_h"] < DB1_TEST_END_H)
    runs = {
        "DB1 (own test period)": apply_detector(det1, db1[test1.to_numpy()], lab1[test1.to_numpy()], "DB1 frozen", cols),
        "DB7, frozen DB1 detector": apply_detector(det1, db7[t7 >= calib_h], lab7[t7 >= calib_h], "frozen DB1", cols),
        "DB7, re-calibrated": apply_detector(det7, db7[t7 >= calib_h], lab7[t7 >= calib_h], "re-calibrated", cols),
    }
    return {"runs": runs, "det_db1": det1, "det_db7": det7}


def transfer_metrics(runs: dict, events: dict) -> pd.DataFrame:
    """Per run: curves scored, % of normal curves flagged, events with an alarm in their window."""
    rows = []
    for name, r in runs.items():
        normal = r["event_id"] < 0
        ev = events[name]
        hit = r[~normal & r["alarm"]]["event_id"].unique()
        in_run = r[~normal]["event_id"].unique()
        rows.append({"run": name, "curves": len(r), "normal_curves": int(normal.sum()),
                     "normal_flagged_pct": 100 * float(r.loc[normal, "alarm"].mean()),
                     "events_with_curves": len(in_run), "events_detected": len(hit),
                     "threshold_z": float(r["threshold"].iloc[0]),
                     "root_of_false_alarms": r.loc[normal & r["alarm"], "root_variable"].value_counts().to_dict(),
                     "detected_event_ids": sorted(int(i) for i in hit), "event_rows_total": len(ev)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ forecast transfer


def db7_health_series(db7: pd.DataFrame, baseline_h: float = DB7_BASELINE_H, set_in_block: int = 1,
                      position: int = 3) -> pd.DataFrame:
    """One point per block (third curve of the first set, the conditioning block left out): dv_mV above the
    median of the points before baseline_h."""
    s = db7[(db7["set_in_block"] == set_in_block) & (db7["position"] == position) & (db7["block"] >= 1)]
    s = s.sort_values("time_h")
    base = s.loc[s["time_h"] < baseline_h, "V_3_mV"].median()
    out = pd.DataFrame({"block": s["block"].to_numpy(int), "time_h": s["time_h"].to_numpy(float),
                        "dv_mV": s["V_3_mV"].to_numpy(float) - base, "regime": 0})
    out.attrs["baseline_mV"] = float(base)
    return out.reset_index(drop=True)


class KalmanFixed(rul.KalmanTrend):
    """Kalman local linear trend with noise variances fixed from another cell (no estimation on this one)."""

    def __init__(self, params, name: str = "Kalman, DB1 noise"):
        self.fixed = np.asarray(params, float)
        self.name = name

    def fit(self, t, y):
        t = np.asarray(t, float) / self.scale_h
        y = np.asarray(y, float)
        self.params = self.fixed
        _, self.x, self.P = self._filter(t, y, self.params)
        self.t0 = t[-1]
        return self


class TransferGBM:
    """Quantile boosting trained on DB1 pairs only (`db1_rul` lag features), applied to the new cell's last point."""
    extrapolates = False

    def __init__(self, t_src, y_src, horizons, seed: int = 0, max_iter: int = 150, name: str = "boosting, DB1-trained"):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.name = name
        self.models = {}
        t_src, y_src = np.asarray(t_src, float), np.asarray(y_src, float)
        for h in horizons:
            X, z, _ = rul.training_pairs(t_src, y_src, float(h), t_src[-1] + 1e9)
            ms = []
            for q in rul.QUANTILES:
                m = HistGradientBoostingRegressor(loss="quantile", quantile=float(q), max_iter=max_iter,
                                                  learning_rate=0.05, max_depth=3, min_samples_leaf=8, random_state=seed)
                ms.append(m.fit(X, z))
            self.models[float(h)] = ms

    def fit(self, t, y):
        self.t, self.y = np.asarray(t, float), np.asarray(y, float)
        self.t0 = self.t[-1]
        self.f0 = rul.lag_features(self.t, self.y, len(self.t) - 1)
        return self

    def predict(self, t_future):
        tf = np.atleast_1d(np.asarray(t_future, float))
        out = np.full((len(tf), len(rul.QUANTILES)), np.nan)
        for k, h in enumerate(tf - self.t0):
            ms = self.models.get(float(round(h)))
            if ms is not None:
                out[k] = self.f0[0] + np.sort([m.predict(self.f0[None, :])[0] for m in ms])
        return out


def db1_kalman_params(db1_series: pd.DataFrame) -> np.ndarray:
    """Noise variances (r, q_level, q_slope) estimated on all DB1 points before the transition."""
    s = db1_series[db1_series["time_h"] < DB1_TRANSITION_H[0]]
    k = rul.KalmanTrend().fit(s["time_h"].to_numpy(float), s["dv_mV"].to_numpy(float))
    return k.params


def db7_origins(series: pd.DataFrame, first_h: float = CALIB_H, step_h: float = 100.0) -> np.ndarray:
    t = series["time_h"].to_numpy(float)
    return np.array(sorted({float(t[t <= t0][-1]) for t0 in np.arange(first_h, t[-1], step_h)}))


def db7_models(db1_series: pd.DataFrame, horizons=DB7_HORIZONS_H, seed: int = 0) -> list:
    s1 = db1_series[db1_series["time_h"] < DB1_TRANSITION_H[0]]
    return [rul.Persistence(), rul.LinearTrend(), rul.LinearTrend(300.0), rul.KalmanTrend(),
            KalmanFixed(db1_kalman_params(db1_series)),
            TransferGBM(s1["time_h"], s1["dv_mV"], horizons, seed)]


# ------------------------------------------------------------------ second unseen cell: DB2 PEM2 (pure DC)
#
# DB2 has no impedance, no area and only nine polarisation curves, but a ~1 Hz voltage log at a constant 2 A.
# The detector is therefore moved on one channel: the cell voltage (mV), DB1's voltage at 3 A/cm2 on its
# curves and DB2's hourly median voltage at 2 A, both as trend residuals. The forecast uses one point per day.

DB2_CALIB_H = 300.0  # as for DB7
DB2_FEATURE = ("V_3_mV",)  # DB2's voltage at 2 A is put in this column so that the DB1 detector applies


def db2_detector_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly DB2 rows (db2.hourly) with the voltage in the V_3_mV column and its trend residual."""
    d = hourly[["time_h", "V_mV"]].rename(columns={"V_mV": "V_3_mV"})
    return trend_residuals(d, cols=DB2_FEATURE)


def db2_labels(rows: pd.DataFrame, breaks: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Event windows of the log breaks (db2.breaks), same rule as `db1_detect` and DB7."""
    ev = add_windows(breaks.copy(), rows["time_h"].to_numpy(float))
    return label_rows(rows["time_h"].to_numpy(float), ev), ev


def db2_transfer_runs(db1_res: pd.DataFrame, lab1: np.ndarray, db2_res: pd.DataFrame, lab2: np.ndarray,
                      q: float = 0.99, calib_h: float = DB2_CALIB_H) -> dict:
    """Voltage-only detector: DB1 own test period, DB2 with the frozen DB1 detector, DB2 re-calibrated."""
    cols = DB2_FEATURE
    det1 = fit_detector(db1_res, lab1, FIT_WINDOW_H, q, cols)
    det2 = fit_detector(db2_res, lab2, (0.0, calib_h), q, cols)
    t1, t2 = db1_res["time_h"].to_numpy(float), db2_res["time_h"].to_numpy(float)
    test1 = (t1 >= FIT_WINDOW_H[1]) & (t1 < DB1_TEST_END_H)
    runs = {
        "DB1 (own test period), voltage only": apply_detector(det1, db1_res[test1], lab1[test1], "DB1 frozen", cols),
        "DB2, frozen DB1 detector": apply_detector(det1, db2_res[t2 >= calib_h], lab2[t2 >= calib_h], "frozen DB1", cols),
        "DB2, re-calibrated": apply_detector(det2, db2_res[t2 >= calib_h], lab2[t2 >= calib_h], "re-calibrated", cols),
    }
    return {"runs": runs, "det_db1": det1, "det_db2": det2}
