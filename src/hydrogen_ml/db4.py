"""DB4: IEEE PHM Data Challenge 2014, two 5-cell PEM fuel-cell stacks of FCLAB.

Source: Harel F. (2021) IEEE PHM Data Challenge 2014, dataUBFC, doi 10.25666/DATAUBFC-2021-07-19, licence
CC BY-NC-SA (key `harel_2021_phm2014data`). Data paper: Pahon et al. 2022, Data in Brief 45, 108601,
doi 10.1016/j.dib.2022.108601 (`pahon_2022_impact`). NC licence: the data are not included in this repository; no figure or table
row from these data without FCLAB's written consent.

What the files hold (checked against the data):
- Two 1 kW stacks, 5 cells of 100 cm2, at 70 A (0.70 A/cm2). FC1 ran quasi-stationary for 1,154 h, FC2 with
  current ripples for 1,020 h. Ageing files log every ~30 s: time (ageing hours, characterisations not counted),
  U1-U5, Utot, J, I, temperatures, pressures, flows and air humidity. Excel parts stop at 65,535 rows (the
  old .xls row limit), so FC1 has 3 parts and FC2 an .xlsx and a .csv (";" separator, "," decimals).
- Boundary and restart timestamps appear twice (15 in FC1, 19 in FC2) with different values. In FC2 a few
  samples around each characterisation were logged with the current off (open-circuit voltage up to ~4.5 V):
  these give the "spikes" of hourly means that papers remove. Both are dropped here (`clean_ageing`).
- FC2 from 505.14 h (the .csv part, dated 2022 in the zip): Utot is ~55 mV below U1 + ... + U5, while before
  505 h, and in all of FC1, Utot equals the sum of the cells to the last digit. All five cells rise after the
  characterisation at that time (a recovery) while Utot falls, so Utot carries an offset there. This module therefore
  uses Ucells = U1 + ... + U5 and Pcells = Ucells * I (`hourly`); `utot_minus_cells_mV` shows the step.
- Polarisation curves (0-1 A/cm2) and EIS (20, 45, 70 A; FC1 also before the curve at 70 A) at 8 times per
  stack. Only inventoried here. FC2_EIS70A_postpola_T035.xlsx holds its table as ";" text in one
  column; `read_table` splits it.
- Each characterisation is followed by a reversible recovery: the voltage jumps up by ~10-55 mV and decays over
  tens of hours. A model fitted through it sees a false improvement, so `recovery_mask` can leave out the
  first hours after each event (Bressel et al. 2016; Jouin et al. 2016).

The PHM 2014 RUL task (Wang et al. 2020 eq. 4; Zhang et al. 2024; Allal et al. 2024): FC2 is known up to 550 h;
predict the time until losses of 3.5, 4.0, 4.5, 5.0 and 5.5 % "of the initial" value (power for Zhang and
Allal, total voltage for Wang). Score = mean over the 5 thresholds of A_i, with Er_i = 100 (actual - predicted)
/ actual, A_i = exp(-ln(0.5) Er_i / 5) if Er_i <= 0 (late prediction), exp(ln(0.5) Er_i / 20) if Er_i > 0.
The deposit holds no true RUL values (Allal et al. 2024 say the same), so each paper built its own.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DB4_DIR = RAW / "DB4-phm2014-fclab" / "FC1_FC2_Excel" / "FC1_FC2_Excel"
DB4_PROCESSED = PROCESSED / "DB4"

STACK_DIRS = {"FC1": "FC1_Without_Ripples_Excel", "FC2": "FC2_With_Ripples_Excel"}
AGEING_PARTS = {"FC1": ("FC1_Ageing_part1.xlsx", "FC1_Ageing_part2.xlsx", "FC1_Ageing_part3.xlsx"),
                "FC2": ("FC2_Ageing_part1.xlsx", "FC2_Ageing_part2.csv")}
CHAR_NOMINAL_H = {"FC1": (0, 48, 185, 348, 515, 658, 823, 991),   # landing page and file names
                  "FC2": (0, 35, 182, 343, 515, 666, 830, 1016)}
N_CELLS = 5
AREA_CM2 = 100.0
I_NOMINAL_A = 70.0
I_TOL_A = 3.0          # samples further than 3 A from 70 A are characterisation edges (FC2 ripple stays inside)
EVENT_WINDOW_H = 12.0  # a data event (current off, repeated timestamp) within 12 h of a nominal time
RECOVERY_MASK_H = 24.0  # our pick; 0 and 48 h also tested
FIT_BIN_H = 2.0  # trend models are fitted on 2-h means (our pick: halves the Kalman and particle-filter cost)
HORIZONS_H = (24, 100, 250)  # rolling-origin forecast horizons on the ~1,000 h records
T_PRED_H = 550.0
THRESHOLDS_PCT = (3.5, 4.0, 4.5, 5.0, 5.5)

# Wang et al. 2020 (J. Power Sources 448, 227591), Table 4 (FC2, thresholds on total voltage) and Table 5
WANG_ACTUAL_RUL_H = (21.4442, 194.1917, 209.7127, 384.3280, 386.7023)
WANG_PREDICTED_RUL_H = {"PF": (62.0146, 194.0457, 209.0492, 381.5899, 389.0192),
                        "LSTM": (31.0495, 193.6087, 209.7391, 384.6244, 396.7766),
                        "RF": (21.1680, 195.4130, 220.0520, 372.1420, 385.4316),
                        "S-LSTM": (21.3727, 192.0786, 209.3473, 374.2352, 387.8917)}
WANG_SCORES = {"PF": 0.7765, "LSTM": 0.7352, "RF": 0.8525, "S-LSTM": 0.9633}
# Wang et al. 2020, Table 3: FC1, prediction from start points 651, 751, 851 h (MAPE in %, RMSE in V)
WANG_FC1_TABLE3 = {"RF": {"mape_pct": (0.3644, 0.3290, 0.0314), "rmse_V": (0.0157, 0.0140, 0.0015)},
                   "S-LSTM": {"mape_pct": (0.0944, 0.0836, 0.0633), "rmse_V": (0.0047, 0.0039, 0.0036)}}
WANG_FC1_STARTS_H = (651, 751, 851)
# Zhang et al. 2024 (Int. J. Hydrogen Energy 89, 634-647), Table 5: FC2 estimated RUL and Er (%) at 550 h
ZHANG_FC2_EST_H = (371, 346, 334, 369, 331)
ZHANG_FC2_ER_PCT = (20.8955, 26.2260, 28.7846, 21.3220, 29.4243)

CELL_COLS = ("U1", "U2", "U3", "U4", "U5")
OPERATING_COLS = ("TinH2", "ToutH2", "TinAIR", "ToutAIR", "TinWAT", "ToutWAT", "PinAIR", "PoutAIR", "PoutH2",
                  "PinH2", "DinH2", "DoutH2", "DinAIR", "DoutAIR", "DWAT", "HrAIRFC")
_NAME_FIX = {"Ustack": "Utot"}


# --- reading ---------------------------------------------------------------------------------------

def _short(col) -> str:
    c = str(col).replace("\ufeff", "").replace("ï»¿", "").strip()
    c = c.split(" (")[0].strip()
    return _NAME_FIX.get(c, c)


def read_table(path: Path | str) -> pd.DataFrame:
    """One ageing, polarisation or EIS file (.xlsx first sheet, or .csv with ';' and decimal ',')."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    else:
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            it = wb.worksheets[0].iter_rows(values_only=True)
            head = next(it)
            rows = [r for r in it if r and r[0] is not None]
        finally:
            wb.close()
        df = pd.DataFrame(rows, columns=head)
        if df.shape[1] == 1 and ";" in str(head[0]):  # FC2_EIS70A_postpola_T035.xlsx: csv text in one column
            cols = str(head[0]).split(";")
            vals = [str(v).replace(",", ".").split(";") for v in df.iloc[:, 0]]
            df = pd.DataFrame(vals, columns=cols)
    df.columns = [_short(c) for c in df.columns]
    if "fREQUENCY/hZ" in df.columns:
        df = df.rename(columns={"fREQUENCY/hZ": "freq_Hz", "r/oHM": "re_ohm", "i/oHM": "im_ohm"})
    return df.apply(pd.to_numeric, errors="coerce")


def list_files(root: Path | None = None) -> pd.DataFrame:
    """Every data file with stack, kind (ageing / pola / eis), current, pre/post and nominal time."""
    root = Path(root or DB4_DIR)
    rows = []
    for stack, sub in STACK_DIRS.items():
        for p in sorted((root / sub).iterdir()):
            if p.suffix.lower() not in (".xlsx", ".csv"):
                continue
            n = p.stem
            m = re.match(r"FC\d_EIS(\d+)A_(pre|post)pola_T(\d+)$", n)
            mp = re.match(r"FC\d_Pola_T(\d+)$", n)
            if m:
                kind, cur, when, t = "eis", int(m.group(1)), m.group(2), int(m.group(3))
            elif mp:
                kind, cur, when, t = "pola", np.nan, "", int(mp.group(1))
            elif "Ageing" in n:
                kind, cur, when, t = "ageing", np.nan, "", np.nan
            else:
                kind, cur, when, t = "other", np.nan, "", np.nan
            rows.append({"stack": stack, "file": p.name, "kind": kind, "current_A": cur, "eis_when": when,
                         "t_label_h": t, "bytes": p.stat().st_size})
    return pd.DataFrame(rows)


def read_ageing(stack: str, root: Path | None = None) -> pd.DataFrame:
    """All ageing parts of one stack, as logged (repeated timestamps kept), with a `part` column."""
    root = Path(root or DB4_DIR)
    parts = []
    for k, name in enumerate(AGEING_PARTS[stack], start=1):
        d = read_table(root / STACK_DIRS[stack] / name)
        d.insert(0, "part", k)
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    return out.rename(columns={"Time": "time_h"})


def clean_ageing(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop current-off samples (|I - 70 A| > 3 A), then repeated timestamps (first kept); sort by time."""
    off = (raw["I"] - I_NOMINAL_A).abs() > I_TOL_A
    d = raw[~off]
    dup = d.duplicated("time_h", keep="first")
    d = d[~dup].sort_values("time_h", kind="stable").reset_index(drop=True)
    report = {"rows_raw": int(len(raw)), "rows_current_off": int(off.sum()),
              "rows_repeated_time": int(dup.sum()), "rows_clean": int(len(d)),
              "repeated_times_raw": int(raw.duplicated("time_h").sum())}
    return d, report


def data_events(raw: pd.DataFrame) -> pd.DataFrame:
    """Times where the log shows an interruption: start of a current-off run, or a repeated timestamp."""
    t = raw["time_h"].to_numpy(float)
    off = ((raw["I"] - I_NOMINAL_A).abs() > I_TOL_A).to_numpy()
    starts = [t[i] for i in range(len(t)) if off[i] and (i == 0 or not off[i - 1])]
    rep = np.unique(t[raw.duplicated("time_h", keep=False).to_numpy()])
    ev = [{"time_h": float(x), "kind": "current off"} for x in starts]
    ev += [{"time_h": float(x), "kind": "repeated timestamp"} for x in rep]
    ev = pd.DataFrame(ev, columns=["time_h", "kind"]).sort_values("time_h").reset_index(drop=True)
    return ev


def characterisation_events(raw: pd.DataFrame, stack: str, window_h: float = EVENT_WINDOW_H) -> pd.DataFrame:
    """Map each nominal characterisation time (> 0) to the nearest data event within window_h hours."""
    ev = data_events(raw)
    rows = []
    for c in CHAR_NOMINAL_H[stack][1:]:
        cand = ev[(ev["time_h"] - c).abs() <= window_h]
        if cand.empty:
            rows.append({"nominal_h": c, "event_h": np.nan, "kind": "", "shift_h": np.nan})
            continue
        j = (cand["time_h"] - c).abs().idxmin()
        rows.append({"nominal_h": c, "event_h": float(cand.at[j, "time_h"]), "kind": cand.at[j, "kind"],
                     "shift_h": float(cand.at[j, "time_h"] - c)})
    return pd.DataFrame(rows)


def hourly(clean: pd.DataFrame) -> pd.DataFrame:
    """Mean of every column per ageing hour [h, h+1); time_h = h + 0.5.

    Added: Ucells = U1 + ... + U5 (V), P = Utot * I and Pcells = Ucells * I (W, from hourly means).
    """
    d = clean.drop(columns=["part"], errors="ignore")
    g = d.assign(hour=np.floor(d["time_h"]).astype(int)).groupby("hour")
    h = g.mean(numeric_only=True)
    h["n"] = g.size()
    h["time_h"] = h.index.to_numpy(float) + 0.5
    h["Ucells"] = h[list(CELL_COLS)].sum(axis=1)
    h["P"] = h["Utot"] * h["I"]
    h["Pcells"] = h["Ucells"] * h["I"]
    return h.reset_index()


def recovery_mask(time_h, events_h, after_h: float = RECOVERY_MASK_H) -> np.ndarray:
    """True where a point lies in [event, event + after_h) of any characterisation event."""
    t = np.asarray(time_h, float)
    m = np.zeros(len(t), bool)
    if after_h <= 0:
        return m
    for e in np.asarray(events_h, float):
        if np.isfinite(e):
            m |= (t >= e) & (t < e + after_h)
    return m


HEALTH_KINDS = ("Pcells", "Ucells", "P", "Utot")


def utot_minus_cells_mV(h: pd.DataFrame) -> np.ndarray:
    """Utot - (U1 + ... + U5) per hour, in mV."""
    return (h["Utot"].to_numpy(float) - h["Ucells"].to_numpy(float)) * 1000.0


def loss_pct(h: pd.DataFrame, kind: str = "Pcells") -> np.ndarray:
    """Loss in % of the first hour's value of Pcells, Ucells, P or Utot."""
    if kind not in HEALTH_KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    x = h[kind].to_numpy(float)
    return 100.0 * (1.0 - x / x[0])


def loss_series(h: pd.DataFrame, kind: str = "Pcells", events_h=(), mask_h: float = RECOVERY_MASK_H,
                bin_h: float = 1.0) -> pd.DataFrame:
    """Loss as a rising health indicator in mV of stack voltage: loss_pct / 100 x first-hour Ucells x 1000.

    For kind Ucells this is the voltage loss in mV; for a power it is the voltage loss that the same relative
    power loss would be at constant current. Recoveries masked, optional coarser bins. Columns time_h, dv_mV,
    regime (0), as the db1_rul models expect.
    """
    t = h["time_h"].to_numpy(float)
    y = loss_pct(h, kind) / 100.0 * h["Ucells"].iloc[0] * 1000.0
    keep = ~recovery_mask(t, events_h, mask_h) & np.isfinite(y)
    s = pd.DataFrame({"time_h": t[keep], "dv_mV": y[keep]})
    if bin_h > 1.0:
        b = np.floor((s["time_h"] - 0.5) / bin_h)
        s = s.groupby(b).mean().reset_index(drop=True)
    s["regime"] = 0
    return s


def threshold_levels(h: pd.DataFrame, pct=THRESHOLDS_PCT) -> np.ndarray:
    """Thresholds in the dv_mV unit of `loss_series` for losses of pct % of the first hour's value."""
    return np.asarray(pct, float) / 100.0 * h["Ucells"].iloc[0] * 1000.0


# --- RUL ground truth and the PHM 2014 score ---------------------------------------------------------------

def first_crossing(t, loss_mV, thr_mV: float, after_h: float = T_PRED_H, k: int = 5) -> float:
    """First time > after_h where the trailing median of k points reaches thr (causal); inf if never."""
    t = np.asarray(t, float)
    med = pd.Series(np.asarray(loss_mV, float)).rolling(k, min_periods=k).median().to_numpy()
    hit = np.nonzero((med >= thr_mV) & (t > after_h))[0]
    return float(t[hit[0]]) if len(hit) else np.inf


def permanent_crossing(t, loss_mV, thr_mV: float, k: int = 5) -> float:
    """Time after which the trailing median never falls back below thr; inf if it ends below."""
    t = np.asarray(t, float)
    med = pd.Series(np.asarray(loss_mV, float)).rolling(k, min_periods=k).median().to_numpy()
    below = ~(med >= thr_mV)
    idx = np.nonzero(below)[0]
    last = idx[-1] if len(idx) else -1
    return float(t[last + 1]) if last + 1 < len(t) else np.inf


def phm_accuracy(actual_rul, predicted_rul) -> pd.DataFrame:
    """Er (%) and A per threshold. A predicted RUL of inf (never reached) gives A = 0."""
    a = np.asarray(actual_rul, float)
    p = np.asarray(predicted_rul, float)
    er = 100.0 * (a - p) / a
    with np.errstate(over="ignore", invalid="ignore"):  # np.where evaluates both branches
        acc = np.where(er <= 0, np.exp(-np.log(0.5) * er / 5.0), np.exp(np.log(0.5) * er / 20.0))
    acc = np.where(np.isfinite(er), acc, 0.0)
    return pd.DataFrame({"actual_rul_h": a, "predicted_rul_h": p, "er_pct": er, "accuracy": acc})


def phm_score(actual_rul, predicted_rul) -> float:
    """PHM 2014 final score: mean of the accuracies over the thresholds."""
    return float(phm_accuracy(actual_rul, predicted_rul)["accuracy"].mean())


def predicted_rul(model, t_tr, y_tr, t0: float, thr_mV, grid_h: float = 1.0, max_h: float = 3000.0) -> np.ndarray:
    """Fit on (t_tr, y_tr) and return, per threshold, the first grid time from t0 where the median reaches it.

    0 if the forecast median at t0 is already at the threshold; inf if it is not reached within max_h.
    """
    model.fit(t_tr, y_tr)
    tg = t0 + np.arange(0.0, max_h + grid_h, grid_h)
    med = model.predict(tg)[:, 3]
    out = []
    for thr in np.atleast_1d(thr_mV):
        hit = np.nonzero(med >= thr)[0]
        out.append(float(tg[hit[0]] - t0) if len(hit) else np.inf)
    return np.array(out)


class FC1Template:
    """FC1's loss curve as the shape of FC2's: y2(t) = c + y1(a t), a and c fitted on FC2's past.

    The 'FC1 -> FC2' link of the challenge: FC1 is fully known, FC2 is the same stack design under ripple.
    a is found on a grid (0.5-4), c by least squares. Past the end of FC1 (a t > FC1's last hour) the curve
    continues with FC1's slope over its last 200 h. Interval from the residual SD (Gaussian).
    """
    name = "FC1 shape, time-scaled"
    extrapolates = True

    def __init__(self, t1, y1, grid=np.linspace(0.5, 4.0, 351), smooth_h: int = 25):
        t1, y1 = np.asarray(t1, float), np.asarray(y1, float)
        self.t1 = t1
        self.y1 = pd.Series(y1).rolling(smooth_h, center=True, min_periods=1).median().to_numpy()
        m = t1 >= t1[-1] - 200.0
        self.tail_slope = np.polyfit(t1[m], self.y1[m], 1)[0]
        self.grid = grid

    def _curve(self, tt, a):
        u = a * np.asarray(tt, float)
        base = np.interp(u, self.t1, self.y1)
        past = u > self.t1[-1]
        return np.where(past, self.y1[-1] + self.tail_slope * (u - self.t1[-1]), base)

    def fit(self, t, y):
        t, y = np.asarray(t, float), np.asarray(y, float)
        best = (np.inf, 1.0, 0.0)
        for a in self.grid:
            f = self._curve(t, a)
            c = float(np.mean(y - f))
            sse = float(np.sum((y - f - c) ** 2))
            if sse < best[0]:
                best = (sse, a, c)
        self.sse, self.a, self.c = best
        self.sd = float(np.sqrt(self.sse / max(1, len(t) - 2)))
        return self

    def predict(self, t_future):
        from .db1_rul import _gauss_q

        tf = np.atleast_1d(np.asarray(t_future, float))
        return _gauss_q(self.c + self._curve(tf, self.a), np.full(len(tf), self.sd))


# --- right vs wrong evaluation on DB4 ----------------------------------------------------------------------

def _feats(t, y, i):
    lev = y[max(0, i - 2): i + 1].mean()
    out = [lev]
    for w in (50.0, 150.0):
        m = (t >= t[i] - w) & (np.arange(len(t)) <= i)
        out.append(np.polyfit(t[m], y[m], 1)[0] * 1000.0 if m.sum() >= 3 else np.nan)
    j = np.searchsorted(t, t[i] - 20.0)
    out.append(lev - y[j] if j < i else np.nan)
    return out


def wrong_vs_right(h: pd.DataFrame, kind: str = "Ucells", split_h: float = T_PRED_H, horizon_h: float = 100.0,
                   seed: int = 0) -> pd.DataFrame:
    """Same gradient-boosting model on the hourly loss of one stack, one wrong choice at a time.

    Right: chronological split at split_h (train targets observed before split_h, test origins after it), causal
    features (level, slopes over 50 and 150 h, change over 20 h), no time input, 100 h horizon, the model predicts
    the change from the current level. Wrong rows: random 5-fold split; time as an input; centred 25 h median
    before the split; one step (next hour); the 5 cell voltages of the target hour as inputs (their sum is the
    target: the leak of papers that feed all logged variables), with the boosting model and with a linear model
    (trees cannot extrapolate below the training range, so the leak shows fully only in the linear one); the
    operating variables of the target hour; all wrong together. Scores on the level: MAE (mV), MAPE of the health
    value (%; the stack voltage for Ucells), R2; persistence beside. No recovery mask: every hour is a target.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t = h["time_h"].to_numpy(float)
    y_raw = loss_series(h, kind, mask_h=0.0)["dv_mV"].to_numpy(float)
    v0 = float(h["Ucells"].iloc[0])
    cells = h[list(CELL_COLS)].to_numpy(float)
    ops = h[list(OPERATING_COLS)].to_numpy(float)

    def dataset(step, centred, with_time, extra):
        y = pd.Series(y_raw).rolling(25, center=True, min_periods=1).median().to_numpy() if centred else y_raw
        X, z, ti, pers = [], [], [], []
        for i in range(len(t)):
            j = i + 1 if step else int(np.searchsorted(t, t[i] + horizon_h))
            if j >= len(t) or (not step and abs(t[j] - (t[i] + horizon_h)) > 0.6):
                continue
            f = _feats(t, y, i)
            if with_time:
                f.append(t[i])
            if extra == "cells":
                f.extend(cells[j])
            elif extra == "ops":
                f.extend(ops[j])
            X.append(f)
            z.append(y[j])
            ti.append(t[i])
            pers.append(f[0])
        return np.array(X), np.array(z), np.array(ti), np.array(pers)

    settings = [
        ("right: chronological, causal, no time, 100 h", dict(step=False, centred=False, with_time=False, extra=None, split="chrono")),
        ("random split instead of chronological", dict(step=False, centred=False, with_time=False, extra=None, split="random")),
        ("time as an input", dict(step=False, centred=False, with_time=True, extra=None, split="chrono")),
        ("centred smoothing before the split", dict(step=False, centred=True, with_time=False, extra=None, split="chrono")),
        ("one step (next hour) instead of 100 h", dict(step=True, centred=False, with_time=False, extra=None, split="chrono")),
        ("cell voltages of the target hour as inputs", dict(step=False, centred=False, with_time=False, extra="cells", split="chrono")),
        ("cell voltages of the target hour, linear model", dict(step=False, centred=False, with_time=False, extra="cells", split="chrono", linear=True)),
        ("operating variables of the target hour as inputs", dict(step=False, centred=False, with_time=False, extra="ops", split="chrono")),
        ("all wrong together", dict(step=True, centred=True, with_time=True, extra="cells", split="random")),
    ]
    rows = []
    for label, cfg in settings:
        X, z, ti, pers = dataset(cfg["step"], cfg["centred"], cfg["with_time"], cfg["extra"])
        h_eff = 1.0 if cfg["step"] else horizon_h
        if cfg["split"] == "chrono":
            folds = [(np.nonzero(ti + h_eff <= split_h)[0], np.nonzero(ti >= split_h)[0])]
        else:
            folds = list(KFold(5, shuffle=True, random_state=seed).split(X))
        pred, true, base = [], [], []
        for tr, te in folds:
            if cfg.get("linear"):
                m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1e-3))
            else:
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=8,
                                                  random_state=seed)
            m.fit(X[tr], (z - pers)[tr])
            pred.append(m.predict(X[te]) + pers[te])
            true.append(z[te])
            base.append(pers[te])
        pred, true, base = map(np.concatenate, (pred, true, base))
        v_true = v0 - true / 1000.0

        def mape(p):
            return float(np.mean(np.abs((v0 - p / 1000.0) - v_true) / v_true) * 100.0)

        rows.append({"setting": label, "n_test": len(true),
                     "model_mae_mV": mean_absolute_error(true, pred), "model_mape_pct": mape(pred),
                     "model_r2": r2_score(true, pred),
                     "persistence_mae_mV": mean_absolute_error(true, base), "persistence_mape_pct": mape(base),
                     "persistence_r2": r2_score(true, base)})
    return pd.DataFrame(rows)


def same_hour_rul(h_train: pd.DataFrame, h_target: pd.DataFrame, cols, thr_mV, kind: str = "Pcells",
                  t0: float = T_PRED_H) -> np.ndarray:
    """RUL of the target stack when the variables of every future hour are model inputs (the literature's leak).

    A standardised linear model (ridge) learns the health value from `cols` of the same hour on h_train (FC1 and
    the target's hours up to t0); the target's later hours are then 'predicted' from their own measured
    variables, and the RUL is read on that series as on the truth (first causal crossing after t0).
    """
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cols = list(cols)
    m = make_pipeline(StandardScaler(), Ridge(alpha=1e-3))
    m.fit(h_train[cols].to_numpy(float), h_train[kind].to_numpy(float))
    t = h_target["time_h"].to_numpy(float)
    x = h_target[kind].to_numpy(float).copy()
    fut = t > t0
    x[fut] = m.predict(h_target.loc[fut, cols].to_numpy(float))
    loss = 100.0 * (1.0 - x / x[0]) / 100.0 * h_target["Ucells"].iloc[0] * 1000.0
    return np.array([first_crossing(t, loss, thr, after_h=t0) - t0 for thr in np.atleast_1d(thr_mV)])


def literature_fc1_test(h: pd.DataFrame, start_h: float, seed: int = 0) -> pd.DataFrame:
    """The FC1 test of Wang et al. 2020: train on hours before start_h, predict Utot of every later hour.

    Inputs as in the paper: the other 24 logged variables of the same hour (cell voltages included), so this
    is a reconstruction, not a forecast. Next to it: the same model without the cell voltages, and persistence
    (last training hour carried forward, and previous hour). MAPE (%) and RMSE (V) as in their Table 3.
    """
    from sklearn.ensemble import RandomForestRegressor

    cols_all = list(CELL_COLS) + ["J", "I"] + list(OPERATING_COLS)
    tr = h[h["time_h"] < start_h]
    te = h[h["time_h"] >= start_h]
    y_te = te["Utot"].to_numpy(float)

    def metrics(name, p):
        return {"start_h": start_h, "model": name, "n_test": len(y_te),
                "mape_pct": float(np.mean(np.abs(p - y_te) / y_te) * 100.0),
                "rmse_V": float(np.sqrt(np.mean((p - y_te) ** 2)))}

    rows = []
    for name, cols in (("random forest, all 24 variables of the hour", cols_all),
                       ("random forest, without the cell voltages", [c for c in cols_all if c not in CELL_COLS])):
        m = RandomForestRegressor(300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
        m.fit(tr[cols].to_numpy(float), tr["Utot"].to_numpy(float))
        rows.append(metrics(name, m.predict(te[cols].to_numpy(float))))
    rows.append(metrics("persistence, last training hour", np.full(len(y_te), tr["Utot"].iloc[-1])))
    prev = h["Utot"].shift(1)[h["time_h"] >= start_h].to_numpy(float)
    rows.append(metrics("persistence, previous hour (one step)", prev))
    return pd.DataFrame(rows)
