"""DB4: RealHyFC 10-cell PEM fuel-cell stack, 200 heavy-duty load cycles.

Source: Fensterle E. et al. (2026) Underlying data of the paper "Spatially Resolved Electrochemical
Characterization of a PEM Fuel Cell Stack During Durability Testing", Zenodo, doi 10.5281/zenodo.20715542,
licence CC BY 4.0 (key `fensterle_2026_stackdata`). Paper: Fensterle et al. 2026, Int. J. Hydrogen Energy 250,
156060, doi 10.1016/j.ijhydene.2026.156060 (`fensterle_2026_spatially`).

What Loadcycle_data.zip holds (checked against the data):
- 17 csv files (";" separator, UTF-8 with BOM, 66 columns or 67) for load cycles 0 to 200: one row per second,
  8.6 million rows, 27/01/2025 to 26/07/2025. The stack has 10 cells of 280 cm2. A cycle lasts ~12 h under load:
  a heavy-duty profile with three short stops and one long one. The hours of this module are hours under load
  (`OpHrs2`), as the paper defines its operating hours; `OpHrs` is a bench counter that also runs without load.
- U6 is NOT a cell. A board that maps the current density sits between cells 5 and 6 and takes the sixth voltage
  channel (about -0.024 V at 504 A). The ten cells are U1-U5 and U7-U11 (`CELLS`). The file's own average,
  U.S.AveCell, leaves U6 out, as here.
- Above 1,000 h the bench counter is written with a thousands comma ("1,000.02"), which a numeric parser rejects
  or cuts. For 102 s on 15/05/2025 it reads 85,614 to 85,715 h instead of 1,547.5 h. `load_h` has neither problem.
- Headers differ: cycles 51-70 have a column CalHrs in place of MIN(`U.S [V]`), cycles 134-150 have an extra one.
- The current is set in steps. `plateaus` cuts the log at each change of set point and at each gap, leaves out the
  first 60 s and keeps the means. The highest step, 504 A (1.8 A/cm2), is the paper's reference point for ageing.
- The test was stopped on purpose after 200 cycles. There is no failure, so no true remaining life to score.

The module asks (1) how well simple models forecast the mean cell voltage at 504 A, from past data only, and (2) what
happens when a model gets the cell voltages of the same moment as inputs, as published models of the PHM 2014
fuel-cell benchmark do (Wang et al. 2020 feed the five cell voltages of the hour whose stack voltage they predict).
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import db1_rul as RU
from .paths import PROCESSED, RAW

DB4_DIR = RAW / "DB4-realhyfc-stack"
DB4_PROCESSED = PROCESSED / "DB4"
LOAD_ZIP = "Loadcycle_data.zip"
LOAD_URL = "https://zenodo.org/api/records/20715542/files/Loadcycle_data.zip/content"
LOAD_MD5 = "4e61ce711970548e3452be691915f11d"

CELLS = ("U1", "U2", "U3", "U4", "U5", "U7", "U8", "U9", "U10", "U11")
BOARD = "U6"  # current-density board between cells 5 and 6, not a cell
AREA_CM2 = 280.0
SET_REF_A = 504.0  # 1.8 A/cm2
SETTLE_S = 60  # rows left out after each change of set point
GAP_S = 5.0  # a longer step between two rows ends a plateau
TOL_A = 2.0  # measured current within 2 A of the set point
BIN_H = 12.0  # one point per 12 h under load, about one cycle
BASE_POINTS = 5  # voltage loss counted from the mean of the first 5 points
ORIGIN_STEP_H = 100.0
HORIZONS_H = (100, 250, 500)
SPLIT_H = 1000.0

# file header -> short name; the operating signals are the ones a plant could log
COLUMNS = {
    "DateTime": "time", "OpHrs [h]": "bench_h", "OpHrs2 [h]": "load_h", "I.S.set [A]": "set_A", "I.S.act [A]": "I_A",
    "U.S.AveCell [V]": "U_file_mean", **{f"U{i} [V]": f"U{i}" for i in range(1, 12)},
    "Stoic.S.A [-]": "stoich_a", "Stoic.S.C [-]": "stoich_c", "RH.Si.A  [%]": "rh_a", "RH.Si.C [%]": "rh_c",
    "p.Si.A [kPag]": "p_in_a", "p.So.A [kPag]": "p_out_a", "p.Si.C [kPag]": "p_in_c", "p.So.C [kPag]": "p_out_c",
    "T.Si.A [°C]": "T_in_a", "T.So.A [°C]": "T_out_a", "T.Si.C [°C]": "T_in_c", "T.So.C [°C]": "T_out_c",
    "T.Si.CL [°C]": "T_in_cool", "T.So.CL [°C]": "T_out_cool", "F.Si.H.A [nl/min]": "flow_h2",
    "F.Si.Air.C [nl/min]": "flow_air", "F.Si.CL [l/min]": "flow_cool",
}
OPERATING = tuple(COLUMNS.values())[17:]
DOUBLES = ("bench_h", "load_h")


# --- reading ----------------------------------------------------------------------------------------------

def md5(path: Path | str, block: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def list_files(zip_path: Path | None = None) -> pd.DataFrame:
    """The csv files of the archive in cycle order: name, first and last cycle, bytes unpacked."""
    rows = []
    with zipfile.ZipFile(zip_path or DB4_DIR / LOAD_ZIP) as z:
        for i in z.infolist():
            m = re.search(r"_(\d+)-(\d+)\.csv$", i.filename)
            if m:
                rows.append({"file": i.filename, "cycle_first": int(m[1]), "cycle_last": int(m[2]), "bytes": i.file_size})
    return pd.DataFrame(rows).sort_values("cycle_first").reset_index(drop=True)


def read_header(zip_path: Path, name: str) -> list[str]:
    """Column names of one csv of the archive, as written."""
    with zipfile.ZipFile(zip_path) as z, z.open(name) as f:
        return f.readline().decode("utf-8-sig").rstrip("\r\n").split(";")


def read_file(zip_path: Path, name: str) -> pd.DataFrame:
    """One csv straight from the archive, short names, thousands commas removed, columns it lacks as NaN.

    Everything is read as text first: a numeric reader would stop at "1,000.02".
    """
    import pyarrow as pa
    import pyarrow.csv as pc

    conv = pc.ConvertOptions(include_columns=list(COLUMNS), include_missing_columns=True,
                             column_types={c: pa.string() for c in COLUMNS})
    parts = []
    with zipfile.ZipFile(zip_path) as z, z.open(name) as f:
        reader = pc.open_csv(pa.PythonFile(f, mode="r"), read_options=pc.ReadOptions(block_size=1 << 25),
                             parse_options=pc.ParseOptions(delimiter=";"), convert_options=conv)
        for batch in reader:
            t = batch.to_pandas()
            d = {"time": pd.to_datetime(t["DateTime"], errors="coerce")}
            for long, short in COLUMNS.items():
                if short != "time":
                    x = pd.to_numeric(t[long].str.replace(",", "", regex=False), errors="coerce")
                    d[short] = x.astype("float64" if short in DOUBLES else "float32")
            parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True)


def inventory_row(d: pd.DataFrame) -> dict:
    """What one file holds: rows, dates, hours, gaps, time under load, repeated times, false counter values."""
    dt = d["time"].diff().dt.total_seconds().to_numpy()[1:]
    on = d["I_A"].to_numpy() > 1.0
    m = (d["set_A"].round() == SET_REF_A) & ((d["I_A"] - SET_REF_A).abs() < TOL_A)
    return {
        "rows": len(d), "start": d["time"].iloc[0], "end": d["time"].iloc[-1], "median_step_s": float(np.median(dt)),
        "steps_not_after": int((dt <= 0).sum()), "gaps_over_60s": int((dt > 60).sum()),
        "gap_h": float(dt[dt > 60].sum() / 3600), "recorded_h": float(dt[dt <= 60].sum() / 3600),
        "current_on_h": float(dt[(dt <= 60) & on[1:]].sum() / 3600), "load_h_first": d["load_h"].min(),
        "load_h_last": d["load_h"].max(), "bench_h_max": d["bench_h"].max(),
        "bench_h_false": int((d["bench_h"] > d["bench_h"].median() + 1000).sum()),
        "current_missing": int(d["I_A"].isna().sum()), "rows_at_504A": int(m.sum()),
        "board_mV_at_504A": float(d.loc[m, BOARD].mean() * 1000) if m.any() else np.nan,
    }


# --- constant-current plateaus ------------------------------------------------------------------------------

def plateaus(d: pd.DataFrame, settle_s: int = SETTLE_S, tol_A: float = TOL_A, gap_s: float = GAP_S) -> pd.DataFrame:
    """One row per stretch at a constant set point above 1 A: means after the first settle_s rows (1 Hz)."""
    new = (d["set_A"].diff().abs() > 1.0) | (d["time"].diff().dt.total_seconds() > gap_s)
    seg = new.cumsum()
    k = d.groupby(seg).cumcount()
    keep = (k >= settle_s) & (d["set_A"] > 1.0) & ((d["I_A"] - d["set_A"]).abs() < tol_A)
    g = d[keep].assign(seg=seg[keep])
    out = g.groupby("seg").mean(numeric_only=True)
    out.insert(0, "time", g.groupby("seg")["time"].min())
    out.insert(1, "n", g.groupby("seg").size())
    out["set_A"] = out["set_A"].round()
    return out.reset_index(drop=True)


def build_plateaus(zip_path: Path | None = None, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the 17 files one by one; return (plateaus of all files, inventory table)."""
    zip_path = zip_path or DB4_DIR / LOAD_ZIP
    files = list_files(zip_path)
    P, inv = [], []
    for r in files.itertuples():
        head = read_header(zip_path, r.file)
        d = read_file(zip_path, r.file)
        inv.append({"cycles": f"{r.cycle_first}-{r.cycle_last}", "columns": len(head),
                    "missing": ", ".join(c for c in COLUMNS if c not in head), **inventory_row(d)})
        P.append(plateaus(d).assign(cycles=inv[-1]["cycles"]))
        if log:
            log(f"{r.file}: {len(d):,} rows, {len(P[-1]):,} plateaus")
    return pd.concat(P, ignore_index=True), pd.DataFrame(inv)


# --- health series ------------------------------------------------------------------------------------------

def health(p: pd.DataFrame, set_A: float = SET_REF_A, bin_h: float = BIN_H, min_n: int = 1) -> pd.DataFrame:
    """Mean voltages (mV) at one current step, one row per bin of load hours.

    Ucell: mean of the ten cells. dv_mV: loss of Ucell from its mean over the first BASE_POINTS bins, so that ageing
    is a rising curve, as for the electrolysers; regime 0 throughout (the models of `db1_rul` expect both).
    """
    s = p[(p["set_A"] == set_A) & (p["n"] >= min_n)].copy()
    s[list(CELLS) + [BOARD]] *= 1000.0
    h = s.groupby(np.floor(s["load_h"] / bin_h)).mean(numeric_only=True)
    h = h.rename(columns={"load_h": "time_h"}).reset_index(drop=True)
    h["Ucell"] = h[list(CELLS)].mean(axis=1)
    h["dv_mV"] = h["Ucell"].iloc[:BASE_POINTS].mean() - h["Ucell"]
    h["regime"] = 0
    return h


def slope_uV_h(h: pd.DataFrame, t_from: float = 0.0, t_to: float = np.inf, col: str = "dv_mV") -> float:
    """Loss rate by least squares over [t_from, t_to], in uV/h."""
    m = (h["time_h"] >= t_from) & (h["time_h"] <= t_to)
    return float(np.polyfit(h.loc[m, "time_h"], h.loc[m, col], 1)[0] * 1000.0)


# --- forecasts from past data only ----------------------------------------------------------------------------

class LogLaw:
    """dv = a + b ln(t), least squares on the past; t-distribution interval. Two parameters, like the line."""
    name = "log law"
    extrapolates = True

    def fit(self, t, y):
        X = np.column_stack([np.ones(len(t)), np.log(np.asarray(t, float))])
        self.beta, *_ = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)
        res = y - X @ self.beta
        self.dof = max(1, len(t) - 2)
        self.s = float(np.sqrt(res @ res / self.dof))
        self.xtx_inv = np.linalg.inv(X.T @ X)
        return self

    def predict(self, t_future):
        tf = np.atleast_1d(np.asarray(t_future, float))
        X = np.column_stack([np.ones(len(tf)), np.log(tf)])
        sd = self.s * np.sqrt(1 + np.einsum("ij,jk,ik->i", X, self.xtx_inv, X))
        return RU._t_q(X @ self.beta, sd, self.dof)


def forecast_models() -> list:
    return [RU.Persistence(), RU.LinearTrend(), RU.LinearTrend(500.0), LogLaw(), RU.KalmanTrend()]


def rolling(h: pd.DataFrame, step_h: float = ORIGIN_STEP_H, min_train_h: float = 400.0, horizons=HORIZONS_H) -> pd.DataFrame:
    """Forecasts of dv_mV from origins every step_h hours; each model sees only the points before its origin."""
    org = RU.origins(h, step_h=step_h, min_train_h=min_train_h)
    return RU.rolling_forecasts(h, forecast_models(), org, horizons=horizons)


def split_errors(h: pd.DataFrame, split_h: float = SPLIT_H) -> pd.DataFrame:
    """Models fitted on the hours before split_h, mean absolute error (mV) on all the hours after it."""
    tr = h["time_h"] < split_h
    t, y = h["time_h"].to_numpy(), h["dv_mV"].to_numpy()
    rows = []
    for m in forecast_models():
        m.fit(t[tr], y[tr])
        # persistence has no interval, and so returns NaN, where the past is shorter than the horizon: take its level
        q = np.full((~tr).sum(), m.lev) if isinstance(m, RU.Persistence) else m.predict(t[~tr])[:, 3]
        rows.append({"model": m.name, "split_h": split_h, "n_test": int((~tr).sum()),
                     "mae_mV": float(np.abs(q - y[~tr]).mean())})
    return pd.DataFrame(rows)


# --- the leak: measurements of the same moment as inputs --------------------------------------------------------

def same_moment(h: pd.DataFrame, split_h: float = SPLIT_H) -> pd.DataFrame:
    """Linear models that get signals of the very hours they 'predict', trained before split_h, tested after.

    Inputs: the ten cell voltages (their mean is the target); the nine other cells for each cell in turn; the
    operating signals without any voltage. Mean absolute error in mV, beside persistence for the same target.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tr = (h["time_h"] < split_h).to_numpy()
    cells = list(CELLS)
    ops = [c for c in OPERATING if h[c].notna().all() and h.loc[tr, c].std() > 0]

    def mae(cols, target):
        m = make_pipeline(StandardScaler(), LinearRegression()).fit(h.loc[tr, cols], h.loc[tr, target])
        return float(np.abs(m.predict(h.loc[~tr, cols]) - h.loc[~tr, target]).mean())

    def persistence(target):
        return float(np.abs(h.loc[tr, target].iloc[-3:].mean() - h.loc[~tr, target]).mean())

    one_out = [mae([c for c in cells if c != k], k) for k in cells]
    rows = [
        {"inputs": "ten cell voltages of the same moment", "target": "mean cell voltage",
         "mae_mV": mae(cells, "Ucell"), "persistence_mV": persistence("Ucell")},
        {"inputs": "nine other cells of the same moment", "target": "each cell in turn (mean of 10)",
         "mae_mV": float(np.mean(one_out)), "persistence_mV": float(np.mean([persistence(k) for k in cells]))},
        {"inputs": f"{len(ops)} operating signals of the same moment", "target": "mean cell voltage",
         "mae_mV": mae(ops, "Ucell"), "persistence_mV": persistence("Ucell")},
    ]
    return pd.DataFrame(rows)


def random_against_time(h: pd.DataFrame, test_share: float = 0.2, repeats: int = 20, seed: int = 0) -> dict:
    """A random forest on the hour alone: error with random test points, and with the last test_share as the test."""
    from sklearn.ensemble import RandomForestRegressor

    t, y = h[["time_h"]].to_numpy(), h["dv_mV"].to_numpy()
    n, k = len(y), int(round(len(y) * (1 - test_share)))
    rng = np.random.default_rng(seed)

    def mae(tr, te, s):
        m = RandomForestRegressor(300, random_state=s).fit(t[tr], y[tr])
        return float(np.abs(m.predict(t[te]) - y[te]).mean())

    rand = []
    for s in range(repeats):
        idx = rng.permutation(n)
        rand.append(mae(idx[:k], idx[k:], s))
    return {"random_mae_mV": float(np.mean(rand)), "random_sd_mV": float(np.std(rand)),
            "time_mae_mV": mae(np.arange(k), np.arange(k, n), seed), "n_test": n - k, "time_split_h": float(t[k, 0])}
