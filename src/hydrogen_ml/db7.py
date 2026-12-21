"""DB7: PEM water electrolysis single cell under an accelerated stress test (AST), 1,402 h.

Source: Rex, Bensmann, Hanke-Rauschenbach, "PEMWE Single Cell Dataset under AST Protocol: Electrochemical and
Operational Data (1402 h)", LUH research data repository, version 1.0 (2024), doi 10.25835/yun7znp0, CC BY 4.0.
Paper using it: Woelke et al. 2025, Energy and AI, doi 10.1016/j.egyai.2025.100547. Same Hannover group as DB1.

Protocol (Woelke 2025, pp. 4-5): N115, 2 mg/cm2 Ir black, 1 mg/cm2 Pt/C, 4 cm2, 80 C, anode ambient, cathode
5 bar; 13 h conditioning, then 28 blocks of: 45 h AST (cycled one-minute current segments), characterisation
(three polarisation curves of 38 steps, 0.01-3.6 A/cm2, plus EIS), 1 h at open circuit, second characterisation.

The file has no technique, step or temperature column: one table with time, cell voltage, current density and,
on EIS rows only, frequency and impedance (Ohm, not Ohm cm2; zeros elsewhere). Phases must be found from the
signals: `current_steps` cuts the record into constant-current steps, `label_steps` names each step
(conditioning, AST, polarisation curve, EIS series, open circuit), `polarisation_curves` and `hfr_spectra`
give the health indicators shared with DB1 (cell voltage at fixed current, high-frequency resistance).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DB7_DIR = RAW / "DB7-luh-ast-1402h"
DB7_CSV = DB7_DIR / "PEMWE_single_cell_AST_1402h.csv"
DB7_PROCESSED = PROCESSED / "DB7"
DB7_CACHE = DB7_PROCESSED / "electrochemical.parquet"

CELL_AREA_CM2 = 4.0
RAW_COLUMNS = ["time/s", "Ecell/V", "i/A/cm^2", "freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"]
COLUMNS = ["time_s", "voltage_V", "j_A_cm2", "freq_Hz", "re_ohm", "minus_im_ohm"]
FLOAT32 = ["voltage_V", "j_A_cm2", "freq_Hz", "re_ohm", "minus_im_ohm"]


def read_db7_csv(path: Path | str = DB7_CSV) -> pd.DataFrame:
    """Read the semicolon-separated file; time kept in float64 (s and h), the rest in float32."""
    df = pd.read_csv(path, sep=";", dtype="float64")
    if list(df.columns) != RAW_COLUMNS:
        raise ValueError(f"unexpected header: {list(df.columns)}")
    df.columns = COLUMNS
    for c in FLOAT32:
        df[c] = df[c].astype("float32")
    df.insert(1, "time_h", df["time_s"] / 3600.0)
    return df


def load_db7(path: Path | str = DB7_CSV, cache: Path | str | None = DB7_CACHE) -> pd.DataFrame:
    """Load DB7, using a parquet copy in data/processed/DB7 once it exists (rows unchanged)."""
    path = Path(path)
    if cache is not None:
        cache = Path(cache)
        if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
            return pd.read_parquet(cache)
    df = read_db7_csv(path)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    return df


# ------------------------------------------------------------------ phases

CONDITIONING_H = 13.0
AST_LEVELS = (0.0, 0.9, 1.8, 2.7, 3.6)
POL_STEP_S = (20.0, 55.0)  # polarisation-curve and EIS-series steps last 29-30 s
AST_STEP_S = (55.0, 125.0)  # AST segments last 60 s (120 s when 3.6 A/cm2 repeats)
OCV_MIN_S = 1800.0
FULL_CURVE_STEPS = 30  # 38 set points; a run of at least 30 ascending steps is a full curve
END_WINDOW_S = 10.0  # cell voltage of a step = median of its last 10 s
SET_GAP_H = 1.2  # curves start 0.76 h apart within a set; sets are 2 h apart (EIS series + 1 h OCV)
BLOCK_GAP_H = 6.0  # sets less than 6 h apart belong to the same characterisation block


def current_steps(df: pd.DataFrame, end_window_s: float = END_WINDOW_S) -> pd.DataFrame:
    """Constant-current steps of the non-EIS rows (set point = current rounded to 0.01 A/cm2).

    Steps of one or two rows (the current ramps between set points) are dropped. A step that an EIS
    measurement cuts in two stays one step, because EIS rows are skipped before the cut.
    """
    d = df[df["freq_Hz"] == 0]
    t = d["time_s"].to_numpy()
    jset = np.round(d["j_A_cm2"].to_numpy().astype(float), 2)
    v = d["voltage_V"].to_numpy().astype(float)
    new = np.r_[True, (jset[1:] != jset[:-1]) | (np.diff(t) > 5.0)]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(t)] - 1
    rows = []
    for a, b in zip(starts, ends):
        if b - a + 1 < 3:
            continue
        tail = v[a : b + 1][t[a : b + 1] >= t[b] - end_window_s]
        rows.append((t[a] / 3600, t[b] / 3600, jset[a], b - a + 1, t[b] - t[a], np.median(tail),
                     np.median(v[a : b + 1])))
    out = pd.DataFrame(rows, columns=["t0_h", "t1_h", "j_set", "rows", "dur_s", "V_end", "V_median"])
    return out


def label_steps(steps: pd.DataFrame) -> pd.DataFrame:
    """Add phase, curve, set and block columns.

    phase: conditioning (first 13 h, outside curves), ast, polcurve (run of >= 30 ascending 20-55 s
    steps from <= 0.02 to >= 3.5 A/cm2), polcurve_partial (10-29 such steps), eis_series (shorter
    ascending runs, the EIS at 0.1-3 A/cm2 after the curves), ocv (0 A/cm2 for >= 30 min), other.
    """
    s = steps.copy().reset_index(drop=True)
    s["phase"] = "other"
    cand = s["dur_s"].between(*POL_STEP_S).to_numpy()
    j = s["j_set"].to_numpy()
    run = np.full(len(s), -1)
    r = -1
    for i in range(len(s)):
        if not cand[i]:
            continue
        if i == 0 or not cand[i - 1] or j[i] <= j[i - 1]:
            r += 1
        run[i] = r
    s["run"] = run
    curve = np.full(len(s), -1)
    c = -1
    for rid, g in s[s["run"] >= 0].groupby("run"):
        n = len(g)
        if n >= FULL_CURVE_STEPS and g["j_set"].iloc[0] <= 0.02 and g["j_set"].iloc[-1] >= 3.5:
            c += 1
            s.loc[g.index, "phase"] = "polcurve"
            curve[g.index] = c
        elif n >= 10:
            s.loc[g.index, "phase"] = "polcurve_partial"
        else:
            s.loc[g.index, "phase"] = "eis_series"
    s["curve"] = curve
    free = s["phase"] == "other"
    is_ast = free & s["dur_s"].between(*AST_STEP_S) & s["j_set"].isin(AST_LEVELS) & (s["t0_h"] >= CONDITIONING_H)
    s.loc[is_ast, "phase"] = "ast"
    s.loc[free & (s["j_set"] == 0) & (s["dur_s"] >= OCV_MIN_S), "phase"] = "ocv"
    s.loc[(s["phase"] == "other") & (s["t0_h"] < CONDITIONING_H), "phase"] = "conditioning"
    # sets of three curves and characterisation blocks
    cs = s[s["curve"] >= 0].groupby("curve")["t0_h"].min()
    set_id = np.cumsum(np.r_[True, np.diff(cs.to_numpy()) > SET_GAP_H]) - 1
    set_t = pd.Series(cs.to_numpy(), index=set_id).groupby(level=0).min()
    block_of_set = np.cumsum(np.r_[True, np.diff(set_t.to_numpy()) > BLOCK_GAP_H]) - 1
    s["curve_set"] = s["curve"].map(dict(zip(cs.index, set_id))).fillna(-1).astype(int)
    s["block"] = s["curve_set"].map(dict(enumerate(block_of_set))).fillna(-1).astype(int)
    return s.drop(columns="run")


def polarisation_curves(labelled: pd.DataFrame) -> pd.DataFrame:
    """One row per (curve, set point): time, block, set, position in its set and end-of-step voltage."""
    p = labelled[labelled["phase"] == "polcurve"].copy()
    first = p.groupby("curve")["t0_h"].transform("min")
    p["curve_t_h"] = first
    set_first = p.groupby("curve_set")["curve"].transform("min")
    p["position"] = p["curve"] - set_first + 1
    block_first = p.groupby("block")["curve_set"].transform("min")
    p["set_in_block"] = p["curve_set"] - block_first + 1
    return p[["curve", "curve_t_h", "block", "curve_set", "set_in_block", "position", "j_set", "t0_h", "dur_s",
              "V_end"]].reset_index(drop=True)


def curve_indicators(curves: pd.DataFrame, currents=(1.0, 2.0, 3.0)) -> pd.DataFrame:
    """Wide table, one row per curve: voltage at the given set points (V_1, V_2, V_3, ...)."""
    w = curves[curves["j_set"].isin(currents)].pivot_table(index="curve", columns="j_set", values="V_end")
    w.columns = [f"V_{c:g}".replace(".", "p") for c in w.columns]
    meta = curves.groupby("curve")[["curve_t_h", "block", "curve_set", "set_in_block", "position"]].first()
    return meta.join(w).reset_index()


def hfr_spectra(df: pd.DataFrame, area_cm2: float = CELL_AREA_CM2) -> pd.DataFrame:
    """One row per EIS spectrum (a run of EIS rows with no gap over 5 s).

    HFR = real part where -Im(Z) first turns positive going down from the highest frequency, linearly
    interpolated, in mOhm cm2. NaN when -Im(Z) never changes sign.
    """
    e = df[df["freq_Hz"] > 0]
    t = e["time_s"].to_numpy()
    idx = e.index.to_numpy()
    new = np.r_[True, (np.diff(idx) > 1) | (np.diff(t) > 5.0)]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(t)]
    f = e["freq_Hz"].to_numpy().astype(float)
    re = e["re_ohm"].to_numpy().astype(float)
    im = e["minus_im_ohm"].to_numpy().astype(float)
    jj = e["j_A_cm2"].to_numpy().astype(float)
    rows = []
    for a, b in zip(starts, ends):
        order = np.argsort(-f[a:b])
        ff, rr, ii = f[a:b][order], re[a:b][order], im[a:b][order]
        hfr = np.nan
        k = np.flatnonzero((ii[:-1] <= 0) & (ii[1:] > 0))
        if len(k):
            k = k[0]
            w = -ii[k] / (ii[k + 1] - ii[k])
            hfr = (rr[k] + w * (rr[k + 1] - rr[k])) * area_cm2 * 1000
        rows.append((t[a] / 3600, b - a, ff[0], ff[-1], np.median(jj[a:b]), hfr))
    return pd.DataFrame(rows, columns=["t_h", "points", "f_max_Hz", "f_min_Hz", "j_A_cm2", "hfr_mohm_cm2"])


def ast_voltage(labelled: pd.DataFrame, level: float = 3.6, bin_h: float = 1.0) -> pd.DataFrame:
    """Median end-of-step voltage of the AST segments at one current level, per bin of bin_h hours."""
    a = labelled[(labelled["phase"] == "ast") & (labelled["j_set"] == level)]
    b = np.floor(a["t0_h"] / bin_h) * bin_h
    out = a.groupby(b)["V_end"].agg(["median", "size"]).reset_index()
    out.columns = ["t_h", "V_end", "segments"]
    return out


def block_jumps(labelled: pd.DataFrame, ast: pd.DataFrame, indicators: pd.DataFrame) -> pd.DataFrame:
    """Voltage change across each characterisation block, to locate interruptions.

    ast_jump_mV: mean AST voltage (ast_voltage bins with > 20 segments) in the 2.5 h after the block's last
    curve minus the 2 h before its first curve; set2_minus_set1_V3_mV: mean V at 3 A/cm2 of the second set
    (after the 1 h open circuit) minus the first set.
    """
    rows = []
    for o in labelled.loc[labelled["phase"] == "ocv", "t0_h"]:
        c = indicators[(indicators["curve_t_h"] > o - 4) & (indicators["curve_t_h"] < o + 4)]
        a0, a1 = c["curve_t_h"].min(), c["curve_t_h"].max() + 0.8
        full = ast[ast["segments"] > 20]
        before = full[(full["t_h"] >= a0 - 3) & (full["t_h"] < a0 - 1)]["V_end"].mean()
        after = full[(full["t_h"] > a1 + 0.5) & (full["t_h"] <= a1 + 3)]["V_end"].mean()
        v3 = c.groupby("set_in_block")["V_3"].mean()
        rows.append({"block": int(c["block"].iloc[0]), "ocv_start_h": float(o),
                     "ast_jump_mV": (after - before) * 1000,
                     "set2_minus_set1_V3_mV": (v3.get(2, np.nan) - v3.get(1, np.nan)) * 1000})
    return pd.DataFrame(rows)
