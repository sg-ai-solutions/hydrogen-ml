"""DB1: PEM water electrolysis single cell, more than 20,000 h.

Source: Stein, Bensmann, Gottschalk, Hanke-Rauschenbach, Trinke, "PEMWE Single Cell
Electrochemical Dataset >20 000 h", Zenodo 2026, doi 10.5281/zenodo.23990114, CC BY 4.0.
Protocol, units and special events come from the dataset documentation
(20261021_PEMWE_Documentation.pdf, pages 1-6), which ships with the data.

This module only reads and describes the data. No model here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DB1_DIR = RAW / "DB1-pemwe-hannover"
DB1_CSV = DB1_DIR / "Electrochemical_data.csv.gz"
DB1_PROCESSED = PROCESSED / "DB1"
DB1_CACHE = DB1_PROCESSED / "electrochemical.parquet"

CELL_AREA_CM2 = 4.0  # doc Table 1; impedance in the file is in Ohm, not Ohm cm2

# Raw header (doc Table 2 and Figure 1) -> short names used in the code.
RAW_COLUMNS = [
    "time/h",
    "i/(A/cm2)",
    "voltage/V",
    "freq/Hz",
    "Re(Z)/Ohm",
    "-Im(Z)/Ohm",
    "temperature/C",
    "Technique no.",
    "Technique Loops",
    "Cycle no. within technique",
    "Step no. within cycle",
]
COLUMNS = [
    "time_h",
    "j_A_cm2",
    "voltage_V",
    "freq_Hz",
    "re_ohm",
    "minus_im_ohm",
    "temp_C",
    "technique",
    "loop",
    "cycle",
    "step",
]
FLOAT32 = ["j_A_cm2", "voltage_V", "freq_Hz", "re_ohm", "minus_im_ohm", "temp_C"]
INT16 = ["technique", "loop", "cycle", "step"]

TECHNIQUES = {
    1: "conditioning (0.2 and 1 A/cm2, 30 min each)",
    2: "stress: 20 x (60 min at 2 V + PEIS)",
    3: "characterisation after stress: 3 polarisation curves",
    4: "start-stop: 20 x (30 min OCV + 30 min at 2 V + PEIS)",
    5: "characterisation after start-stop: 3 polarisation curves",
}

# 30 current densities of each polarisation curve, in A/cm2 (doc p. 3).
# Step 2k = 30 s constant current at POL_CURRENTS[k], step 2k + 1 = GEIS at that current.
POL_CURRENTS = [
    0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
    0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
    1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0,
]

# Doc Table 3 (p. 6): time and duration in h; "<1" h stored as 1.0 with duration_text "<1".
_EVENTS = [
    (2344, "2", "laboratory power maintenance", "failure", "failure", "failure"),
    (5057, "<1", "scheduled data extraction", "regular", "regular", "regular"),
    (5609, "1", "short pump error", "unstable", "regular", "regular"),
    (5704, "1", "water supply fail", "unstable", "regular", "regular"),
    (7009, "20", "measurement PC failure", "regular", "regular", "failure"),
    (7742, "<1", "scheduled data extraction", "regular", "regular", "regular"),
    (9764, "<1", "potentiostat failure", "regular", "failure", "failure"),
    (11891, "4", "measurement PC failure", "regular", "regular", "failure"),
    (12115, "<1", "scheduled data extraction", "regular", "regular", "regular"),
    (13145, "35", "measurement PC failure", "regular", "regular", "failure"),
    (13608, "117", "analytic characterization measurements in different test bench", "regular", "regular", "regular"),
    (13845, "3", "test bench transfer", "failure", "failure", "failure"),
    (14102, "1006", "several heater failures and assumed pump aging", "unstable", "regular", "regular"),
    (15128, "8", "heater failure, power supply overvoltage stop and transfer to test channel with intact heater & pump", "failure", "failure", "regular"),
    (15603, "17", "laboratory power fail", "failure", "failure", "failure"),
    (15953, "57", "laboratory power maintenance", "failure", "failure", "failure"),
    (16654, "117", "analytic characterization measurements in different test bench", "regular", "regular", "regular"),
    (16972, "16", "laboratory power maintenance, test bench transfer", "failure", "failure", "failure"),
    (17225, "6", "potentiostat buffer full", "regular", "regular", "failure"),
    (17481, "37", "extended waiting time between polarization curve steps and EIS", "regular", "regular", "regular"),
    (17549, "17", "extended waiting time between polarization curve steps and EIS", "regular", "regular", "regular"),
    (18135, "<1", "scheduled data extraction", "regular", "regular", "regular"),
    (19048, "77", "analytic characterization measurements in different test bench", "regular", "regular", "regular"),
    (19511, "79", "analytic characterization measurements in the same test bench", "regular", "regular", "regular"),
    (19856, "107", "analytic characterization measurements in the same test bench", "regular", "regular", "regular"),
]

# Analytical characterisations cut out of the electrochemical file (doc p. 5), in h.
ANALYTICAL_WINDOWS = [(13610, 13720), (16660, 16770), (19050, 19125), (19511, 19590), (19856, 19963)]

# Water flow change and new test channel (doc Table 1 and Table 3).
REGIME_CHANGE_H = 15100.0

# Stein et al. 2025 (ACS Appl. Mater. Interfaces, doi 10.1021/acsami.4c22455), Pt-coated PTL:
# rates from linear regression of Ecell at 3 A/cm2, third polarisation curve after each stress
# phase, BoT at 150 h: one rate per 1,000 h interval, and the overall rate over 5,000 h. DB1 is very
# likely the same cell, continued (not stated by the authors).
STEIN2025_PT_RATES_UV_H = {"150-1000 h": 17.0, "1000-2000 h": 4.0, "2000-3000 h": 7.0, "3000-4000 h": 8.0,
                           "4000-5000 h": 0.0, "150-5000 h": 7.0}


def events_table() -> pd.DataFrame:
    """Special events of doc Table 3 as a DataFrame (start_h, end_h, flags)."""
    ev = pd.DataFrame(
        _EVENTS,
        columns=["time_h", "duration_text", "event", "heater_temperature", "power_supply", "data_recording"],
    )
    ev["duration_h"] = ev["duration_text"].map(lambda s: 1.0 if s == "<1" else float(s))
    ev["end_h"] = ev["time_h"] + ev["duration_h"]
    ev["kind"] = np.where(
        ev["event"].str.contains("scheduled|analytic|waiting", regex=True),
        "planned or protocol",
        "unplanned",
    )
    return ev[["time_h", "end_h", "duration_h", "duration_text", "event", "kind",
               "heater_temperature", "power_supply", "data_recording"]]


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the 11 raw columns to short names, checking the header first."""
    got = [c.strip() for c in df.columns]
    if len(got) != len(RAW_COLUMNS):
        raise ValueError(f"expected {len(RAW_COLUMNS)} columns, got {len(got)}: {got}")
    norm = lambda s: s.replace("\u2013", "-").replace("\u2212", "-").replace(" ", "").lower()
    bad = [(g, r) for g, r in zip(got, RAW_COLUMNS) if norm(g) != norm(r)]
    if bad:
        raise ValueError(f"unexpected header: {bad}")
    out = df.copy()
    out.columns = COLUMNS
    return out


def _cast(df: pd.DataFrame) -> pd.DataFrame:
    df["time_h"] = df["time_h"].astype("float64")
    for c in FLOAT32:
        df[c] = df[c].astype("float32")
    for c in INT16:
        df[c] = df[c].astype("int16")
    return df


def read_db1_csv(path: Path | str = DB1_CSV) -> pd.DataFrame:
    """Read the gzip CSV with pyarrow (10 million rows, about 10-30 s)."""
    import pyarrow as pa
    import pyarrow.csv as pacsv

    # Read straight into small types (about 0.5 GB in memory instead of 0.9 GB).
    small = dict(zip(COLUMNS, RAW_COLUMNS))
    types = {small["time_h"]: pa.float64()}
    types.update({small[c]: pa.float32() for c in FLOAT32})
    types.update({small[c]: pa.int16() for c in INT16})
    with pa.input_stream(str(path), compression="gzip") as f:
        table = pacsv.read_csv(f, convert_options=pacsv.ConvertOptions(column_types=types))
    return _cast(rename_columns(table.to_pandas()))


def load_db1(path: Path | str = DB1_CSV, cache: Path | str | None = DB1_CACHE) -> pd.DataFrame:
    """Load DB1, using a parquet copy in data/processed/DB1 once it exists (rows unchanged)."""
    path = Path(path)
    if cache is not None:
        cache = Path(cache)
        if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
            return pd.read_parquet(cache)
    df = read_db1_csv(path)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    return df


# ---------------------------------------------------------------- inventory


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Min, max, missing and zero counts per column (zeros are fill values in DB1, doc p. 6-7)."""
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "min": s.min(),
            "max": s.max(),
            "n_nan": int(s.isna().sum()),
            "n_zero": int((s == 0).sum()),
            "share_zero": float((s == 0).mean()),
        })
    return pd.DataFrame(rows)


def zero_share_by_technique(df: pd.DataFrame, cols=("j_A_cm2", "voltage_V", "temp_C")) -> pd.DataFrame:
    """Share of exact zeros per technique, outside EIS rows."""
    d = df[df["freq_Hz"] == 0]
    return d.groupby("technique")[list(cols)].agg(lambda s: float((s == 0).mean()))


def time_checks(df: pd.DataFrame) -> dict:
    """Is time strictly increasing? Duplicates, start, end."""
    t = df["time_h"].to_numpy()
    dt = np.diff(t)
    return {
        "n_rows": int(len(df)),
        "start_h": float(t[0]),
        "end_h": float(t[-1]),
        "n_non_increasing_steps": int((dt <= 0).sum()),
        "n_duplicate_times": int(pd.Series(t).duplicated().sum()),
        "n_loops": int(df["loop"].nunique()),
        "max_loop": int(df["loop"].max()),
    }


def sampling_by_technique(df: pd.DataFrame) -> pd.DataFrame:
    """Typical time step (s) per technique and step type, outside EIS rows and gaps over 60 s."""
    d = df[df["freq_Hz"] == 0][["time_h", "technique", "step"]].copy()
    d["dt_s"] = d["time_h"].diff() * 3600.0
    same = (d["technique"] == d["technique"].shift()) & (d["step"] == d["step"].shift())
    d = d[same & (d["dt_s"] > 0) & (d["dt_s"] < 60)]
    return d.groupby("technique")["dt_s"].describe(percentiles=[0.05, 0.5, 0.95])


def find_gaps(df: pd.DataFrame, min_gap_h: float = 0.1, margin_h: float = 2.0) -> pd.DataFrame:
    """Gaps in the time column longer than min_gap_h, matched to doc events and analytical windows."""
    t = df["time_h"].to_numpy()
    dt = np.diff(t)
    idx = np.where(dt > min_gap_h)[0]
    gaps = pd.DataFrame({"start_h": t[idx], "end_h": t[idx + 1], "gap_h": dt[idx]})
    ev = events_table()

    def match(row):
        hit = ev[(ev["time_h"] - margin_h <= row.end_h) & (ev["end_h"] + margin_h >= row.start_h)]
        return "; ".join(f"{int(r.time_h)} h {r.event}" for r in hit.itertuples()) or ""

    def in_window(row):
        for a, b in ANALYTICAL_WINDOWS:
            if a - margin_h <= row.end_h and b + margin_h >= row.start_h:
                return f"{a}-{b} h"
        return ""

    if len(gaps):
        gaps["doc_event"] = gaps.apply(match, axis=1)
        gaps["analytical_window"] = gaps.apply(in_window, axis=1)
    else:
        gaps["doc_event"] = []
        gaps["analytical_window"] = []
    return gaps


def events_with_gaps(gaps: pd.DataFrame, margin_h: float = 2.0) -> pd.DataFrame:
    """For each doc event, the data gap(s) found near it (empty when the data run through)."""
    ev = events_table()
    found = []
    for r in ev.itertuples():
        g = gaps[(gaps["start_h"] <= r.end_h + margin_h) & (gaps["end_h"] >= r.time_h - margin_h)]
        found.append("; ".join(f"{a:.1f}-{b:.1f} h ({c:.1f} h)" for a, b, c in
                               zip(g["start_h"], g["end_h"], g["gap_h"])))
    ev["gaps_in_data"] = found
    return ev


def loop_table(df: pd.DataFrame) -> pd.DataFrame:
    """Start, end, duration, rows and cycles of every (loop, technique) block."""
    g = df.groupby(["loop", "technique"], sort=True)
    out = g.agg(start_h=("time_h", "min"), end_h=("time_h", "max"), n_rows=("time_h", "size"),
                n_cycles=("cycle", "nunique"))
    out["duration_h"] = out["end_h"] - out["start_h"]
    return out.reset_index()


def step_durations(df: pd.DataFrame, techniques=(3, 5)) -> pd.DataFrame:
    """Duration (s) and rows of each constant-current step of the polarisation curves."""
    m = df["technique"].isin(techniques) & (df["freq_Hz"] == 0) & (df["step"] % 2 == 0)
    d = df.loc[m, ["time_h", "loop", "technique", "cycle", "step"]]
    g = d.groupby(["loop", "technique", "cycle", "step"], sort=False)["time_h"]
    out = pd.DataFrame({"duration_s": (g.max() - g.min()) * 3600.0, "n_rows": g.size()})
    return out.reset_index()


def polcurve_points(df: pd.DataFrame, window_s: tuple[float, float] = (20.0, 30.0),
                    techniques=(3, 5)) -> pd.DataFrame:
    """One point per constant-current step of every polarisation curve.

    Voltage = median over window_s seconds after the step start (the end of the 30 s step),
    so that the hold before a delayed EIS (doc p. 6) does not enter. Steps with no point in
    the window use their last 3 points (flagged in `window`).
    """
    m = df["technique"].isin(techniques) & (df["freq_Hz"] == 0) & (df["step"] % 2 == 0)
    cols = ["time_h", "j_A_cm2", "voltage_V", "temp_C", "loop", "technique", "cycle", "step"]
    d = df.loc[m, cols].copy()
    keys = ["loop", "technique", "cycle", "step"]
    t0 = d.groupby(keys, sort=False)["time_h"].transform("min")
    d["elapsed_s"] = (d["time_h"] - t0) * 3600.0
    inwin = d[(d["elapsed_s"] >= window_s[0]) & (d["elapsed_s"] <= window_s[1])]
    agg = dict(time_h=("time_h", "median"), j_meas=("j_A_cm2", "median"),
               voltage_V=("voltage_V", "median"), temp_C=("temp_C", "median"),
               n_points=("time_h", "size"))
    a = inwin.groupby(keys, sort=False).agg(**agg)
    a["window"] = "in window"
    missing = d.groupby(keys, sort=False).size().index.difference(a.index)
    if len(missing):
        rest = d.set_index(keys).loc[missing].reset_index()
        b = rest.groupby(keys, sort=False).tail(3).groupby(keys, sort=False).agg(**agg)
        b["window"] = "last 3 points"
        a = pd.concat([a, b])
    a = a.reset_index()
    k = (a["step"] // 2).to_numpy(dtype=int)
    table = np.array(POL_CURRENTS + [np.nan])
    a["j_set"] = table[np.clip(k, 0, len(POL_CURRENTS))]
    return a.sort_values("time_h").reset_index(drop=True)


def hold_current(df: pd.DataFrame, last_min: float = 10.0) -> pd.DataFrame:
    """Current density during the 60 min holds at 2 V of the stress phase (technique 2, step 0).

    Median over the last `last_min` minutes of each hold. This is DB1's main continuous health
    signal: at constant voltage, a loss of performance shows as a lower current density.
    """
    m = (df["technique"] == 2) & (df["step"] == 0) & (df["freq_Hz"] == 0)
    d = df.loc[m, ["time_h", "j_A_cm2", "voltage_V", "temp_C", "loop", "cycle"]]
    keys = ["loop", "cycle"]
    t1 = d.groupby(keys, sort=False)["time_h"].transform("max")
    t0 = d.groupby(keys, sort=False)["time_h"].transform("min")
    tail = d[d["time_h"] >= t1 - last_min / 60.0]
    out = tail.groupby(keys, sort=False).agg(time_h=("time_h", "max"), j_A_cm2=("j_A_cm2", "median"),
                                             voltage_V=("voltage_V", "median"),
                                             temp_C=("temp_C", "median"), n_points=("time_h", "size"))
    dur = (t1 - t0).groupby([d["loop"], d["cycle"]]).first() * 60.0
    out["hold_min"] = dur.reindex(out.index).to_numpy()
    return out.reset_index().sort_values("time_h").reset_index(drop=True)


def hf_intercept(re: np.ndarray, minus_im: np.ndarray) -> tuple[float, str]:
    """High-frequency real-axis intercept of one spectrum ordered from high to low frequency.

    Linear interpolation of Re(Z) where -Im(Z) first goes from negative (inductive) to
    non-negative. With no such crossing, Re(Z) at the highest frequency is used, as in
    Stein et al. 2025 (p. 4); the method is returned so these cases can be counted.
    """
    re = np.asarray(re, float)
    im = np.asarray(minus_im, float)
    ok = np.isfinite(re) & np.isfinite(im)
    re, im = re[ok], im[ok]
    if len(re) == 0:
        return np.nan, "empty"
    for i in range(len(im) - 1):
        if im[i] < 0 <= im[i + 1]:
            w = -im[i] / (im[i + 1] - im[i])
            return float(re[i] + w * (re[i + 1] - re[i])), "intercept"
    return float(re[0]), "re_at_fmax"


def drop_edge_rows(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Drop the first or last row of a spectrum when its frequency is out of sequence.

    The documentation (p. 6-7) warns that the first and last rows of an EIS step can hold data
    of the previous step. A spectrum is swept from high to low frequency, so a first row with a
    lower frequency than the second, or a last row with a higher frequency than the one before,
    is dropped. Rows must be in time order.
    """
    g = d.groupby(keys, sort=False)["freq_Hz"]
    pos = g.cumcount()
    size = g.transform("size")
    nxt = g.shift(-1)
    prv = g.shift(1)
    bad_first = (pos == 0) & (size > 2) & (d["freq_Hz"] < nxt)
    bad_last = (pos == size - 1) & (size > 2) & (d["freq_Hz"] > prv)
    return d[~(bad_first | bad_last)]


def hfr_table(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Vectorised high-frequency intercept for many spectra (same rule as hf_intercept)."""
    d = d.sort_values(keys + ["freq_Hz"], ascending=[True] * len(keys) + [False], kind="stable")
    d = d[np.isfinite(d["re_ohm"]) & np.isfinite(d["minus_im_ohm"])].reset_index(drop=True)
    gid = d.groupby(keys, sort=False).ngroup().to_numpy()
    re = d["re_ohm"].to_numpy(float)
    im = d["minus_im_ohm"].to_numpy(float)
    same = np.r_[False, gid[1:] == gid[:-1]]
    cross = np.zeros(len(d), bool)
    cross[1:] = same[1:] & (im[:-1] < 0) & (im[1:] >= 0)
    first_cross = pd.Series(np.where(cross)[0]).groupby(gid[cross]).first()
    base = d.groupby(gid).agg(time_h=("time_h", "median"), f_max_Hz=("freq_Hz", "max"),
                              f_min_Hz=("freq_Hz", "min"), n_points=("freq_Hz", "size"),
                              temp_C=("temp_C", "median"), j_A_cm2=("j_A_cm2", "median"))
    for k in keys:
        base[k] = d.groupby(gid)[k].first()
    first_idx = d.reset_index().groupby(gid)["index"].first()
    base["hfr_ohm"] = re[first_idx.to_numpy()]
    base["method"] = "re_at_fmax"
    i = first_cross.to_numpy()
    w = -im[i - 1] / (im[i] - im[i - 1])
    base.loc[first_cross.index, "hfr_ohm"] = re[i - 1] + w * (re[i] - re[i - 1])
    base.loc[first_cross.index, "method"] = "intercept"
    base["hfr_mohm_cm2"] = base["hfr_ohm"] * CELL_AREA_CM2 * 1000.0
    cols = keys + ["time_h", "f_max_Hz", "f_min_Hz", "n_points", "temp_C", "j_A_cm2",
                   "hfr_ohm", "hfr_mohm_cm2", "method"]
    return base[cols].sort_values("time_h").reset_index(drop=True)


def hfr_from_eis(df: pd.DataFrame, techniques=(2, 4), drop_edges: bool = True) -> pd.DataFrame:
    """HFR of every spectrum of the given techniques, in Ohm and mOhm cm2.

    Techniques 2 and 4: PEIS at 2 V after each hold. Techniques 3 and 5: GEIS at each current of
    the polarisation curves (odd steps); `j_set` is then the current of the step before.
    """
    m = (df["freq_Hz"] > 0) & df["technique"].isin(techniques)
    cols = ["time_h", "j_A_cm2", "freq_Hz", "re_ohm", "minus_im_ohm", "temp_C", "loop", "technique",
            "cycle", "step"]
    d = df.loc[m, cols]
    keys = ["loop", "technique", "cycle", "step"]
    if drop_edges:
        d = drop_edge_rows(d, keys)
    out = hfr_table(d, keys)
    k = ((out["step"] - 1) // 2).to_numpy(dtype=int)
    table = np.array(POL_CURRENTS + [np.nan])
    is_pol = out["technique"].isin([3, 5]).to_numpy()
    out["j_set"] = np.where(is_pol, table[np.clip(k, 0, len(POL_CURRENTS))], np.nan)
    return out


def eis_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Number of spectra and frequency range per technique."""
    d = df[df["freq_Hz"] > 0]
    g = d.groupby(["technique", "loop", "cycle", "step"], sort=False)["freq_Hz"].agg(["max", "min", "size"])
    return g.groupby("technique").agg(n_spectra=("size", "size"), median_points=("size", "median"),
                                      f_max_median=("max", "median"), f_min_median=("min", "median"))


def linear_rate_uV_h(time_h: np.ndarray, voltage_V: np.ndarray) -> float:
    """Least-squares slope in microvolt per hour."""
    t = np.asarray(time_h, float)
    v = np.asarray(voltage_V, float)
    if len(t) < 2:
        return np.nan
    return float(np.polyfit(t, v, 1)[0] * 1e6)


def degradation_rates(pol: pd.DataFrame, j_set: float = 3.0, technique: int = 3, cycle: int = 2,
                      intervals=((150, 1000), (1000, 5000), (150, 5000),
                                 (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000))) -> pd.DataFrame:
    """Rates of Ecell at j_set (third curve after stress by default) over time intervals, in uV/h."""
    s = pol[(pol["technique"] == technique) & (pol["cycle"] == cycle) & np.isclose(pol["j_set"], j_set)]
    rows = []
    for a, b in intervals:
        w = s[(s["time_h"] >= a) & (s["time_h"] <= b)]
        rows.append({"interval": f"{a}-{b} h", "n_curves": len(w),
                     "rate_uV_h": linear_rate_uV_h(w["time_h"], w["voltage_V"]),
                     "rise_mV_fit": linear_rate_uV_h(w["time_h"], w["voltage_V"]) * (b - a) / 1000.0
                     if len(w) > 1 else np.nan})
    out = pd.DataFrame(rows)
    out["stein2025_uV_h"] = out["interval"].map(STEIN2025_PT_RATES_UV_H)
    return out


def hourly_temperature(df: pd.DataFrame) -> pd.DataFrame:
    """Median cell-block temperature per hour (EIS rows excluded), with the share of odd values."""
    d = df.loc[df["freq_Hz"] == 0, ["time_h", "temp_C"]].copy()
    d["hour"] = np.floor(d["time_h"]).astype(int)
    d["below_60C"] = (d["temp_C"] < 60).astype(float)
    g = d.groupby("hour")
    out = pd.DataFrame({"temp_C": g["temp_C"].median(), "share_below_60C": g["below_60C"].mean()})
    out.index.name = "hour"
    return out.reset_index()
