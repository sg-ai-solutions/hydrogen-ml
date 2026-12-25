"""DB6: PEM and alkaline water electrolysis single cells on a dynamic wind profile (Jülich), up to 961 h.

Source: "Data from dynamic wind profile long-term operation of alkaline and PEM water electrolysis with extraction
of performance data in Python", Jülich DATA, doi 10.26165/JUELICH-DATA/PYGQTO, version 2.0, CC BY (key
`zerressen_2025_windpemdata`). Paper: Pape et al. 2025, Int. J. Hydrogen Energy 127, 51-63,
doi 10.1016/j.ijhydene.2025.03.387 (`pape_2025_performance`). The authors' DynEx.py was read, not run: this
module re-implements the two methods of the paper from its text and that code.

What the files hold (checked against the data):
- AWE_dyn_wind_no_interruption.csv, AWE_dyn_wind_interruption.csv: Timestamp / s, Cell Voltage / V, Current / A
  at 1 s. One 5 cm2 alkaline cell, galvanodynamic profile. First section (no interruptions): 0.9-478.4 h of its own
  clock, a 16 h recording gap at 336.7 h (the profile kept running, paper p. 6) and a 0.9 h break at 467.4 h
  before a restart; the paper leaves out that restart (465-490 h), and so do we (data after the last break).
  Second section (interrupted every ~75 h for I-V curves and EIS): 0.8-379.3 h of its own clock. The authors'
  example script puts the second section at +465 h, so that the record ends at 843 h as in the paper.
- AWE_recorded_curves.csv: the potentiostatic I-V curves of the interruptions (5 s samples, ~4 per step), on the
  clock of the interrupted file. Steps of one sample are capacitive spikes and are dropped.
- PEM_dyn_wind_data.csv: date, time, Unix timestamp, then target and actual current, voltage and temperature for
  five channels at 5 s. Channel 1 is empty; cells 2-5 run the potentiodynamic profile (1.45-2.0 V, 80 C).
  17.64 cm2 cells. A 31 h break at 350 h (I-V and EIS) separates the uninterrupted from the interrupted section.
  Cell 2 is the cell of the paper's figures: its trigger rates match the paper's.
- PEM_recorded_data.csv: same columns, the recorded I-V curves (1.30-2.00 V up and back down, 5 min per step);
  one value per step = mean of the last 10 samples (50 s), as in the paper (p. 5).

Not in the deposit: impedance spectra and HFR, so resistances are compared between the dynamic fit and the
recorded curves only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DB6_DIR = RAW / "DB6-juelich-dynamic-wind"
DB6_PROCESSED = PROCESSED / "DB6"

AREA_AWE_CM2 = 5.0
AREA_PEM_CM2 = 17.64
PEM_CELLS = (2, 3, 4, 5)
PEM_PAPER_CELL = 2
AWE_SECTION2_OFFSET_H = 465.0  # authors' example script: second AWE section starts at 465 h

GAP_FACTOR = 10.0  # a step longer than 10 median sampling steps is a break (authors' code)
CLEAN_AFTER_H = 8.0  # data left out after each break (paper pp. 3-4)
J_REF = 1e-3  # A/cm2, reference current density of the surface model (paper p. 4)

AWE_LEVELS = (0.05, 0.1, 0.2, 0.3)  # A/cm2 (paper p. 6)
PEM_LEVELS = (0.1, 0.7, 1.2, 1.8, 2.4)  # A/cm2: 0.1 (Fig. S9), 0.7-2.4 (Fig. 9)
AWE_FIT_FROM_H = {"uninterrupted": 200.0, "interrupted": 25.0}  # deactivation left out; 25 h as in the example
PEM_FIT_FROM_H = {"uninterrupted": 24.0, "interrupted": 459.0}  # paper pp. 8-9
PEM_RECORDED_TAIL = 10  # samples averaged at the end of each recorded step
AWE_SIGMA_U_V = 500e-6  # AWE test-stand errors, from the authors' example script (none given for PEM)
AWE_SIGMA_I_A = 0.034

AWE_FILES = {"uninterrupted": "AWE_dyn_wind_no_interruption.csv", "interrupted": "AWE_dyn_wind_interruption.csv"}


# --------------------------------------------------------------------------------------------------- readers

def read_awe(section: str, root: Path | None = None) -> pd.DataFrame:
    """One AWE section: time_s (raw), time_h from the first sample, voltage_V, current_A, j_A_cm2."""
    df = pd.read_csv(Path(root or DB6_DIR) / AWE_FILES[section])
    if list(df.columns) != ["Timestamp / s", "Cell Voltage / V", "Current / A"]:
        raise ValueError(f"unexpected header: {list(df.columns)}")
    df.columns = ["time_s", "voltage_V", "current_A"]
    df.insert(1, "time_h", (df["time_s"] - df["time_s"].iloc[0]) / 3600.0)
    df["j_A_cm2"] = df["current_A"] / AREA_AWE_CM2
    return df


def read_pem(cell: int = PEM_PAPER_CELL, root: Path | None = None, recorded: bool = False,
             t0_s: float | None = None) -> pd.DataFrame:
    """One PEM channel: time_s (Unix), time_h from t0_s (default: first sample), voltage, current, j, temperature,
    target voltage."""
    name = "PEM_recorded_data.csv" if recorded else "PEM_dyn_wind_data.csv"
    raw = pd.read_csv(Path(root or DB6_DIR) / name)
    need = [f"{q} Cell {cell} / {u}" for q, u in (("Actual Voltage", "V"), ("Actual Current", "A"),
                                                   ("Actual Temperature", "°C"), ("Target Voltage", "V"))]
    missing = [c for c in ["Unix Timestamp / s", *need] if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    t = raw["Unix Timestamp / s"].to_numpy(float)
    df = pd.DataFrame({"time_s": t, "time_h": (t - (t[0] if t0_s is None else t0_s)) / 3600.0,
                       "voltage_V": raw[need[0]].to_numpy(float), "current_A": raw[need[1]].to_numpy(float),
                       "temp_C": raw[need[2]].to_numpy(float), "target_V": raw[need[3]].to_numpy(float)})
    df["j_A_cm2"] = df["current_A"] / AREA_PEM_CM2
    return df


# --------------------------------------------------------------------------------------------------- breaks

def breaks(time_h: np.ndarray, factor: float = GAP_FACTOR) -> pd.DataFrame:
    """Steps longer than factor x the median sampling step: start (last sample before), end (first after)."""
    t = np.asarray(time_h, float)
    dt = np.diff(t)
    idx = np.where(dt > factor * np.median(dt))[0]
    return pd.DataFrame({"start_h": t[idx], "end_h": t[idx + 1], "duration_h": dt[idx]})


def drop_after_last_break(df: pd.DataFrame, after_h: float) -> pd.DataFrame:
    """Keep rows before the last break that starts after after_h (the AWE restart at 467.4 h)."""
    brk = breaks(df["time_h"].to_numpy())
    late = brk[brk["start_h"] > after_h]
    if late.empty:
        return df
    return df[df["time_h"] <= late["start_h"].iloc[-1]].reset_index(drop=True)


def longest_break(df: pd.DataFrame) -> float:
    """Start time of the longest break (PEM: the 31 h I-V and EIS stop at 350 h between the two sections)."""
    brk = breaks(df["time_h"].to_numpy())
    return float(brk.loc[brk["duration_h"].idxmax(), "start_h"])


def clean(df: pd.DataFrame, clean_after_h: float = CLEAN_AFTER_H) -> tuple[pd.DataFrame, np.ndarray]:
    """Drop rows at zero voltage or non-positive current and the clean_after_h after each break.

    Returns the clean rows and the restart times (first sample after each break), which also serve as nodes of
    the surface fit."""
    d = df[(df["voltage_V"] != 0) & (df["current_A"] > 0)]
    restarts = breaks(d["time_h"].to_numpy())["end_h"].to_numpy()
    t = d["time_h"].to_numpy()
    drop = np.zeros(len(d), bool)
    for r in restarts:
        drop |= (t >= r) & (t <= r + clean_after_h)
    return d[~drop].reset_index(drop=True), restarts


# --------------------------------------------------------------------------------------------------- trigger

def trigger_points(time_h: np.ndarray, voltage: np.ndarray, j: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Times where j crosses level (linear interpolation between samples) and the voltage interpolated there.
    A crossing between two samples more than ten sampling steps apart is left out: nothing was recorded there.

    Adapted from DynEx.py (Martin Florian Seidler, Forschungszentrum Jülich; in the deposit cited above, CC BY).
    Changed: written for arrays, and crossings inside a recording gap are left out."""
    t, v, j = (np.asarray(a, float) for a in (time_h, voltage, j))
    k = np.where(np.diff(np.signbit(j - level)))[0]
    k = k[t[k + 1] - t[k] <= 10 * np.median(np.diff(t))]
    x0, x1, y0, y1 = t[k], t[k + 1], j[k] - level, j[k + 1] - level
    tz = (x0 * y1 - x1 * y0) / (y1 - y0)
    vz = (v[k + 1] - v[k]) / (x1 - x0) * (tz - x0) + v[k]
    return tz, vz


def linear_rate(t: np.ndarray, v: np.ndarray) -> dict:
    """OLS line v = a t + c: slope in uV/h, its standard error, residual SD in mV, n."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    n = t.size
    if n < 3:
        return {"n": n, "rate_uV_h": np.nan, "se_uV_h": np.nan, "resid_sd_mV": np.nan}
    X = np.c_[t - t.mean(), np.ones(n)]
    coef = np.linalg.lstsq(X, v, rcond=None)[0]
    res = v - X @ coef
    se = np.sqrt(res.var(ddof=2) / np.sum((t - t.mean()) ** 2))
    return {"n": n, "rate_uV_h": coef[0] * 1e6, "se_uV_h": se * 1e6, "resid_sd_mV": res.std(ddof=2) * 1e3}


def trigger_rates(df: pd.DataFrame, levels, fit_from_h: float, fit_to_h: float = np.inf) -> pd.DataFrame:
    """Trigger-level method: voltage at each crossing of each current-density level, line fitted over time."""
    rows = []
    for lev in levels:
        tz, vz = trigger_points(df["time_h"], df["voltage_V"], df["j_A_cm2"], lev)
        m = (tz >= fit_from_h) & (tz <= fit_to_h)
        rows.append({"level_A_cm2": lev, **linear_rate(tz[m], vz[m])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------- surface fit

def make_nodes(time_h: np.ndarray, restarts: np.ndarray, min_gap_h: float = 1.0) -> np.ndarray:
    """Nodes of the piecewise-linear parameters: first and last sample plus each restart inside the window
    (not closer than min_gap_h to either end)."""
    t0, t1 = float(np.min(time_h)), float(np.max(time_h))
    inner = [float(r) for r in restarts if t0 + min_gap_h < r < t1 - min_gap_h]
    return np.array([t0, *inner, t1])


def _hat(time_h: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    t = np.asarray(time_h, float)
    k = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, nodes.size - 2)
    w1 = (t - nodes[k]) / (nodes[k + 1] - nodes[k])
    W = np.zeros((t.size, nodes.size))
    W[np.arange(t.size), k] = 1.0 - w1
    W[np.arange(t.size), k + 1] = w1
    return W


def fit_surface(time_h: np.ndarray, voltage: np.ndarray, j: np.ndarray, nodes: np.ndarray,
                sigma_U: float | None = None, sigma_I: float | None = None, area_cm2: float | None = None) -> dict:
    """U(j, t) = r(t) j + b(t) log10(j / J_REF) + n(t), each parameter piecewise linear in t on the nodes.

    The model is linear in the node values, so least squares solves it exactly. Without sigma_U/sigma_I: ordinary
    least squares. With them (test-stand errors in V and A, plus the cell area): the authors' weighted refit,
    each point weighted by 1 / (sigma_U + dU/dj sigma_I / area) at the mean parameters of the first fit (their
    non-negative bounds are not applied). Returns nodes, r (Ohm cm2), b (V/decade), n (V), residual SD in mV."""
    t, v, j = (np.asarray(a, float) for a in (time_h, voltage, j))
    nodes = np.asarray(nodes, float)
    W = _hat(t, nodes)
    X = np.hstack([W * j[:, None], W * np.log10(j / J_REF)[:, None], W])
    p = np.linalg.lstsq(X, v, rcond=None)[0]
    k = nodes.size
    weighted = sigma_U is not None and sigma_I is not None and area_cm2 is not None
    if weighted:
        r, b = p[:k].mean(), p[k:2 * k].mean()
        w = 1.0 / (sigma_U + (r + b / (np.log(10) * j)) * sigma_I / area_cm2)
        p = np.linalg.lstsq(X * w[:, None], v * w, rcond=None)[0]
    res = v - X @ p
    return {"nodes": nodes, "r": p[:k], "b": p[k:2 * k], "n": p[2 * k:],
            "resid_sd_mV": float(res.std() * 1e3), "n_points": int(t.size), "weighted": weighted}


def surface_voltage(fit: dict, j, t_h) -> np.ndarray:
    """Voltage of the fitted surface at current density j and time t_h (clipped to the fitted window)."""
    nodes = fit["nodes"]
    t = np.clip(t_h, nodes[0], nodes[-1])
    r, b, n = (np.interp(t, nodes, fit[k]) for k in ("r", "b", "n"))
    return n + r * np.asarray(j, float) + b * np.log10(np.asarray(j, float) / J_REF)


def surface_rates(fit: dict, j_grid, t0_h: float | None = None, t1_h: float | None = None) -> pd.DataFrame:
    """Average voltage change at fixed j between t0 and t1 (default: the whole fitted window), uV/h."""
    t0 = fit["nodes"][0] if t0_h is None else t0_h
    t1 = fit["nodes"][-1] if t1_h is None else t1_h
    j = np.asarray(j_grid, float)
    rate = (surface_voltage(fit, j, t1) - surface_voltage(fit, j, t0)) / (t1 - t0) * 1e6
    return pd.DataFrame({"j_A_cm2": j, "rate_uV_h": rate})


def zero_crossing(rates: pd.DataFrame) -> float:
    """Current density where the surface rate changes sign (linear interpolation; NaN if none)."""
    j, r = rates["j_A_cm2"].to_numpy(), rates["rate_uV_h"].to_numpy()
    k = np.where(np.diff(np.sign(r)) != 0)[0]
    if k.size == 0:
        return float("nan")
    i = k[0]
    return float(j[i] - r[i] * (j[i + 1] - j[i]) / (r[i + 1] - r[i]))


# --------------------------------------------------------------------------------------------------- recorded curves

def pem_recorded_curves(rec: pd.DataFrame, session_gap_s: float = 600.0, tail: int = PEM_RECORDED_TAIL) -> pd.DataFrame:
    """Rising part of each recorded PEM I-V curve: one row per voltage step (mean of the last `tail` samples)."""
    ts = rec["time_s"].to_numpy()
    session = np.cumsum(np.r_[0, np.diff(ts) > session_gap_s])
    rows = []
    for s in np.unique(session):
        g = rec[session == s]
        tv = g["target_V"].round(3).to_numpy()
        step = np.cumsum(np.r_[0, np.diff(tv) != 0])
        last = -np.inf
        for k in np.unique(step):
            h = g[step == k]
            vset = float(h["target_V"].iloc[0])
            if vset < last:  # the sweep turns back down: rising part done
                break
            last = vset
            end = h.iloc[-tail:]
            rows.append({"session": int(s), "t_h": float(g["time_h"].iloc[0]), "V_set": vset,
                         "voltage_V": float(end["voltage_V"].mean()), "j_A_cm2": float(end["j_A_cm2"].mean())})
    return pd.DataFrame(rows)


def awe_recorded_curves(path: Path | str, t0_s: float, session_gap_s: float = 3600.0,
                        step_mV: float = 5.0, min_samples: int = 3) -> pd.DataFrame:
    """AWE recorded I-V curves: last sample of each voltage step (as in the authors' code); steps with fewer than
    min_samples samples are capacitive spikes and are dropped. t_h on the clock whose first sample is t0_s."""
    df = pd.read_csv(path).iloc[:, :3]
    df.columns = ["time_s", "voltage_V", "current_A"]
    session = np.cumsum(np.r_[0, np.diff(df["time_s"]) > session_gap_s])
    rows = []
    for s in np.unique(session):
        g = df[session == s]
        v = g["voltage_V"].to_numpy()
        step = np.cumsum(np.r_[0, np.abs(np.diff(v)) > step_mV / 1000.0])
        for k in np.unique(step):
            h = g[step == k]
            if len(h) < min_samples:
                continue
            rows.append({"session": int(s), "t_h": (float(g["time_s"].iloc[0]) - t0_s) / 3600.0,
                         "voltage_V": float(h["voltage_V"].iloc[-1]),
                         "j_A_cm2": float(h["current_A"].iloc[-1]) / AREA_AWE_CM2, "samples": len(h)})
    return pd.DataFrame(rows)


def fit_curve(j: np.ndarray, v: np.ndarray) -> dict:
    """Time-free model U(j) = r j + b log10(j / J_REF) + n by OLS on one curve, with standard errors."""
    j, v = np.asarray(j, float), np.asarray(v, float)
    X = np.c_[j, np.log10(j / J_REF), np.ones_like(j)]
    p, *_ = np.linalg.lstsq(X, v, rcond=None)
    res = v - X @ p
    dof = max(j.size - 3, 1)
    cov = res @ res / dof * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return {"r": p[0], "b": p[1], "n": p[2], "r_se": se[0], "b_se": se[1], "resid_sd_mV": res.std(ddof=3) * 1e3}


def compare_recorded(curves: pd.DataFrame, fit: dict, j_min: float, j_max: float) -> pd.DataFrame:
    """Each recorded curve against the surface slice at its time, over j_min..j_max: RMSE, mean offset
    (extracted minus recorded), resistances of the recorded curve and of the surface."""
    rows = []
    for s, g in curves.groupby("session"):
        g = g[(g["j_A_cm2"] >= j_min) & (g["j_A_cm2"] <= j_max)]
        if len(g) < 4:
            continue
        t = float(g["t_h"].iloc[0])
        diff = surface_voltage(fit, g["j_A_cm2"].to_numpy(), t) - g["voltage_V"].to_numpy()
        fc = fit_curve(g["j_A_cm2"], g["voltage_V"])
        inside = fit["nodes"][0] <= t <= fit["nodes"][-1]
        rows.append({"session": int(s), "t_h": t, "inside_fit": bool(inside), "points": len(g),
                     "rmse_mV": float(np.sqrt(np.mean(diff ** 2)) * 1e3), "offset_mV": float(diff.mean() * 1e3),
                     "r_recorded_mohm_cm2": fc["r"] * 1e3, "r_recorded_se": fc["r_se"] * 1e3,
                     "r_surface_mohm_cm2": float(np.interp(np.clip(t, fit["nodes"][0], fit["nodes"][-1]),
                                                           fit["nodes"], fit["r"]) * 1e3)})
    return pd.DataFrame(rows)
