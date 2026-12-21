"""DB2: four PEM water electrolysis single cells under current ripple, 1,000 h campaign (we use PEM2, pure DC).

Source: "Raw IV-curve and continuous-voltage measurements for current-ripple PEM electrolyser degradation study",
Mendeley Data 93jz2rgy4d version 2 (2026), doi 10.17632/93jz2rgy4d.2, CC BY 4.0. Paper ("Effect of current ripple
frequency on the degradation of PEM electrolysers", Journal of Power Sources) not yet published when read.

What the files hold (README.md of the deposit, checked against the data):
- Continuous_voltage/PEMx_continuous_voltage.csv: timestamp, current_A, voltage_V at ~1 Hz, 2024-10-24 to
  2024-12-03, 2 A mean current. Breaks = characterisation sessions.
- IV_curves/PEMx/PEMx_Initial.csv, PEMx_Cycle1..8.csv: current_A, voltage_V, step_index. The README says to
  average rows per step_index, but in version 2 almost every step_index is unique (PEM2 Initial: 20,032 values
  in 20,041 rows; six step-0 rows at zero current separate the parts), so that averaging changes nothing. Each file holds a 31-point descending sweep (3.0 to 0.01 A in 0.1 A steps, rows 1-31), then
  holds of 1,000 rows at 3, 2, 1 and 0.5 A, each followed by ~4,000 rows at 0.01 A.
- Fitted_parameters.csv: R_mem (Ohm), alpha, i_0 (A), I_lim (A), RMSE (V) of the authors' four-parameter model.

Not given: active area (so no current density), temperature, pressure, impedance. Our health indicator is the
cell voltage at 2 A in mV, and only its change is compared with DB1 and DB7.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DB2_DIR = RAW / "DB2-ripple-mendeley" / "PEM_ripple_degradation_data" / "PEM_ripple_degradation_data"
DB2_PROCESSED = PROCESSED / "DB2"
CELLS = {"PEM1": "300 Hz ripple, 50 %", "PEM2": "pure DC", "PEM3": "600 Hz ripple, 50 %",
         "PEM4": "1200 Hz ripple, 50 %"}
CYCLES = ("Initial",) + tuple(f"Cycle{k}" for k in range(1, 9))
SWEEP_ROWS = (1, 31)  # step_index of the descending sweep, both included
FIT_LAST_STEP = 30  # the authors fit 3.0 -> 0.1 A; step 31 (0.01 A) is left out (it reads 0.24 A in PEM1 Initial)
HOLD_CURRENTS_A = (3.0, 2.0, 1.0, 0.5)
HOLD_MIN_ROWS = 500
HOLD_TAIL = 200  # voltage of a hold = median of its last 200 rows
GAP_S = 60.0  # a pause in the ~1 Hz log longer than this is a break
CHARACTERISATION_MIN_H = 0.5  # breaks longer than this are characterisation sessions; shorter = logging pauses
MIN_HOUR_ROWS = 1800  # an hour of the log needs at least half its samples
DAY_H = 24.0
BASELINE_H = 100.0  # rise of the daily series = voltage minus the median of the days before 100 h


def continuous_path(cell: str = "PEM2", root: Path | None = None) -> Path:
    return Path(root or DB2_DIR) / "Continuous_voltage" / f"{cell}_continuous_voltage.csv"


def iv_path(cell: str = "PEM2", cycle: str = "Initial", root: Path | None = None) -> Path:
    return Path(root or DB2_DIR) / "IV_curves" / cell / f"{cell}_{cycle}.csv"


def read_continuous(path: Path | str) -> pd.DataFrame:
    """Continuous log with time_h from the first sample (float64) and the voltage in V."""
    df = pd.read_csv(path)
    if list(df.columns) != ["timestamp", "current_A", "voltage_V"]:
        raise ValueError(f"unexpected header: {list(df.columns)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.insert(1, "time_h", (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds() / 3600.0)
    return df


def breaks(log: pd.DataFrame, gap_s: float = GAP_S) -> pd.DataFrame:
    """Pauses in the log: start (last sample before), end (first sample after), duration, kind, event_id."""
    t = log["time_h"].to_numpy(float)
    i = np.flatnonzero(np.diff(t) * 3600.0 > gap_s)
    out = pd.DataFrame({"time_h": t[i], "end_h": t[i + 1]})
    out["duration_h"] = out["end_h"] - out["time_h"]
    out["kind"] = np.where(out["duration_h"] > CHARACTERISATION_MIN_H, "characterisation", "logging pause")
    out["event_id"] = np.arange(len(out))
    return out


def hourly(log: pd.DataFrame, min_rows: int = MIN_HOUR_ROWS) -> pd.DataFrame:
    """One row per clock hour of the run: median voltage (mV) and current (A), number of samples."""
    h = np.floor(log["time_h"].to_numpy(float))
    g = log.assign(hour=h).groupby("hour")
    out = g.agg(V_mV=("voltage_V", "median"), I_A=("current_A", "median"), rows=("voltage_V", "size")).reset_index()
    out["V_mV"] *= 1000.0
    out.insert(0, "time_h", out["hour"] + 0.5)
    return out[out["rows"] >= min_rows].drop(columns="hour").reset_index(drop=True)


def daily_series(log: pd.DataFrame, day_h: float = DAY_H, baseline_h: float = BASELINE_H) -> pd.DataFrame:
    """Health series for the forecasts: one point per 24 h of the log (median voltage at 2 A), as dv_mV above
    the median of the points before baseline_h. Same columns as the DB1 and DB7 series."""
    d = np.floor(log["time_h"].to_numpy(float) / day_h)
    g = log.assign(day=d).groupby("day").agg(time_h=("time_h", "median"), V=("voltage_V", "median"),
                                                rows=("voltage_V", "size"))
    g = g[g["rows"] >= 0.5 * day_h * 3600.0].reset_index(drop=True)
    base = float(g.loc[g["time_h"] < baseline_h, "V"].median())
    out = pd.DataFrame({"block": np.arange(len(g)), "time_h": g["time_h"].to_numpy(float),
                        "dv_mV": (g["V"].to_numpy(float) - base) * 1000.0, "regime": 0})
    out.attrs["baseline_mV"] = base * 1000.0
    return out


def read_iv(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if list(df.columns) != ["current_A", "voltage_V", "step_index"]:
        raise ValueError(f"unexpected header: {list(df.columns)}")
    return df


def sweep(iv: pd.DataFrame, rows: tuple = SWEEP_ROWS) -> pd.DataFrame:
    """The descending 31-point sweep (one row per set point), sorted by current."""
    s = iv[(iv["step_index"] >= rows[0]) & (iv["step_index"] <= rows[1])]
    return s[["current_A", "voltage_V", "step_index"]].sort_values("current_A").reset_index(drop=True)


def holds(iv: pd.DataFrame, currents=HOLD_CURRENTS_A, tol_a: float = 0.05, min_rows: int = HOLD_MIN_ROWS,
          tail: int = HOLD_TAIL) -> pd.DataFrame:
    """Long constant-current holds after the sweep: set current, rows, voltage = median of the last `tail` rows."""
    c = iv["current_A"].to_numpy(float)
    v = iv["voltage_V"].to_numpy(float)
    out, start = [], 0
    for i in range(1, len(c) + 1):
        if i == len(c) or abs(c[i] - c[start]) > tol_a:
            n = i - start
            if n >= min_rows:
                level = float(np.median(c[start:i]))
                near = [a for a in currents if abs(a - level) <= tol_a]
                if near:
                    out.append({"I_set_A": near[0], "rows": n, "I_A": level,
                                "V_mV": 1000.0 * float(np.median(v[i - min(tail, n):i]))})
            start = i
    return pd.DataFrame(out)


def sweep_slope(s: pd.DataFrame, lo_a: float = 2.0, hi_a: float = 3.0) -> float:
    """dV/dI of the sweep between lo_a and hi_a (Ohm): ohmic resistance plus the small kinetic tail there."""
    m = (s["current_A"] >= lo_a - 1e-6) & (s["current_A"] <= hi_a + 1e-6)
    return float(np.polyfit(s.loc[m, "current_A"], s.loc[m, "voltage_V"], 1)[0])


def cycle_times(brk: pd.DataFrame, end_h: float) -> pd.DataFrame:
    """Run time of each characterisation: Initial before the log (0 h), Cycle1-7 at the seven sessions inside
    the log, Cycle8 after its end. Raises if the log does not hold exactly seven sessions."""
    ses = brk[brk["kind"] == "characterisation"].reset_index(drop=True)
    if len(ses) != 7:
        raise ValueError(f"expected 7 characterisation sessions in the log, found {len(ses)}")
    t = [0.0] + list(ses["time_h"]) + [float(end_h)]
    return pd.DataFrame({"cycle": list(CYCLES), "time_h": t})


# ------------------------------------------------------------------ four-parameter model (our own fit)

R_GAS, FARADAY = 8.314462618, 96485.33212
# Neither is given in the deposit. With these two values our fit of the same equation reproduces the authors'
# alpha and i_0 on PEM2 Initial (both inferred by matching; T rescales alpha, E_rev shifts i_0; R_mem and the
# RMSE do not depend on them).
T_ASSUMED_K = 309.0
E_REV_V = 1.218


START_ALPHA = (0.3, 0.5, 1.0)
START_LOG10_I0 = (-8.0, -5.0, -3.0)
START_I_LIM = (4.0, 50.0)


def model_voltage(i_a, r_ohm, alpha, i0_a, ilim_a, t_k: float = T_ASSUMED_K, e_rev: float = E_REV_V):
    """V = E_rev + b asinh(I / 2 i0) + I R - b ln(1 - I / I_lim), b = R T / (2 alpha F)."""
    i_a = np.asarray(i_a, float)
    b = R_GAS * t_k / (2.0 * alpha * FARADAY)
    conc = -b * np.log(np.clip(1.0 - i_a / ilim_a, 1e-12, None))
    return e_rev + b * np.arcsinh(i_a / (2.0 * i0_a)) + i_a * r_ohm + conc


def fit_model(s: pd.DataFrame, t_k: float = T_ASSUMED_K, e_rev: float = E_REV_V) -> dict:
    """Least-squares fit of model_voltage to the sweep points 1-30 (3.0 -> 0.1 A); I_lim bounded to [3.05, 100] A
    like the authors' values. With these points our RMSE equals the authors' on PEM2 and PEM1 Initial."""
    from scipy.optimize import least_squares

    i, v = s["current_A"].to_numpy(float), s["voltage_V"].to_numpy(float)
    m = s["step_index"].to_numpy() <= FIT_LAST_STEP if "step_index" in s else i > 0.02
    i, v = i[m], v[m]

    def res(x):
        return model_voltage(i, x[0], x[1], 10.0 ** x[2], x[3], t_k, e_rev) - v

    # several starts: the kinetic and mass-transport terms trade off (alpha against i_0 and I_lim), so one start
    # can stop in a worse minimum
    lo, hi = [0.0, 0.05, -14.0, 3.05], [1.0, 2.0, -1.0, 100.0]
    fits = [least_squares(res, [0.1, a0, l0, il], bounds=(lo, hi))
            for a0 in START_ALPHA for l0 in START_LOG10_I0 for il in START_I_LIM]
    r = min(fits, key=lambda f: f.cost)
    return {"R_mem": float(r.x[0]), "alpha": float(r.x[1]), "i_0": float(10.0 ** r.x[2]), "I_lim": float(r.x[3]),
            "RMSE": float(np.sqrt(np.mean(r.fun ** 2)))}
