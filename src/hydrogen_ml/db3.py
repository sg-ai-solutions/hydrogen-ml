"""DB3: two commercial 24-cell PEM fuel-cell short stacks on a WLTC-based accelerated stress test (RWTH Aachen).

Source: "Dataset to: Realistic accelerated stress tests for PEM fuel cells: Test procedure development based on
standardized automotive driving cycles", Zenodo, doi 10.5281/zenodo.13166135, v1.0, CC BY 4.0 (key
`thiele_2024_astdata`). Paper: Thiele et al. 2024, Int. J. Hydrogen Energy 52, 1065-1080,
doi 10.1016/j.ijhydene.2023.08.292 (`thiele_2024_ast`).

What the files hold (checked against the data):
- Snapshots, not a time series: polarisation curves after break-in and after 58, 300 and 528 cycles (stack 1) or
  120 and 449 cycles (stack 2); EIS after break-in and at 6 more points per stack. No cell-voltage log of the
  driving cycles. One cycle = 1,183 s, so 528 cycles = 173.5 h (paper p. 5).
- Polarisation curves: one sheet, 41 points from 1.6 A/cm2 down to ~0.004 A/cm2 and back up; columns current
  density (A/cm2), cells 1, 10, 15 and 24 (mV) and the minimum, average and maximum of all 24 cells (mV).
- EIS: the number in a file name is an operating-condition reference (OperatingParameters.xlsx), NOT a cell. Only
  reference 1 (60 C, 1.5 bar, 70 % RH, air stoichiometry 2) is measured at every point; the others are BoL and EoT
  sweeps of pressure, humidity, temperature and stoichiometry. Each file has 9 sheets: the whole stack, then cells
  1, 3, 5, 10, 15, 20, 22 and 24. Impedance in Ohm (not per area), 76 points: 107 Hz up to 50 kHz, then back down
  to 0.1 Hz. The file's quality column "Sign" is near 1 below 1 kHz, dips (median ~0.7) between 1 and 5 kHz and
  scatters again above 20 kHz; fits keep points with quality >= 0.9 up to 5 kHz (2 and 10 kHz also tested).
- The active area is not given in the paper or the files. `area_from_paper` infers it from Table 2 of the paper
  (ratio of the published mass-transport resistances in mOhm cm2 to ours in Ohm).

Air inlet humidity differs (stack 1: 70 %, stack 2: 50 %) but there is one stack per humidity, so no humidity effect
can be claimed. The tests ended at a bench safety limit (a cell below 200 mV during current ramps, mostly cell 24),
not at an end-of-life threshold.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .paths import PROCESSED, RAW

DB3_DIR = RAW / "DB3-ast-pemfc-zenodo" / "DataSet"
DB3_PROCESSED = PROCESSED / "DB3"

CYCLE_S = 1183.0  # one AST cycle (paper p. 5)
STACKS = (1, 2)
AIR_RH_PCT = {1: 70, 2: 50}  # air inlet relative humidity during the AST (paper p. 4)
EOT_CYCLES = {1: 528, 2: 449}
PC_CELLS = (1, 10, 15, 24)
EIS_SHEETS = ("stack", 1, 3, 5, 10, 15, 20, 22, 24)  # sheet order (OperatingParameters.xlsx, row 2)
EIS_REF = "1"  # standard conditions, the only reference measured at every point
# BoL cycle per cell (paper Table 1): stack 1 cells near the end plate kept breaking in until cycle 300
BOL_CYCLES = {1: {1: 58, 3: 58, 10: 58, 15: 300, 22: 300, 24: 300}, 2: {c: 120 for c in (1, 3, 10, 15, 22, 24)}}
EIS_FMAX_HZ = 5000.0  # our choice (paper: 10 kHz to 10 mHz); 2 and 10 kHz also tested
EIS_MIN_QUALITY = 0.9
EIS_STARTS = 16

# Paper Table 2: Rmt in mOhm cm2, (BoL, EoT), cells 1, 3, 10, 15, 22, 24
PAPER_RMT = {
    (1, 0.3): {1: (106.4, 104.0), 3: (157.1, 239.1), 10: (144.5, 199.0), 15: (272.3, 410.8), 22: (163.8, 229.9),
               24: (312.3, 521.3)},
    (2, 0.3): {1: (86.1, 90.3), 3: (157.5, 156.8), 10: (190.2, 207.2), 15: (163.9, 166.6), 22: (183.2, 229.9),
               24: (308.2, 876.2)},
    (1, 0.7): {1: (158.1, 161.5), 3: (153.8, 202.4), 10: (143.0, 176.0), 15: (184.5, 236.5), 22: (147.0, 171.6),
               24: (143.1, 180.8)},
    (2, 0.7): {1: (142.3, 132.0), 3: (136.1, 144.4), 10: (145.4, 149.6), 15: (139.8, 147.5), 22: (145.1, 147.0),
               24: (161.5, 153.7)},
}
# Paper text: degradation rates at 1.0 A/cm2 in uV/h (cell-voltage monitoring, cycles 300-528 and 120-449, p. 8),
# voltage loss at 0.1 A/cm2 BoL -> EoT in mV (p. 9), break-in rates in uV/h (p. 8)
PAPER_RATE_UV_H = {1: (285.0, 471.0), 2: (173.0, 244.0)}
PAPER_DV01_MV = {1: (4.2, 20.3), 2: (8.0, 16.2)}
PAPER_BREAKIN_UV_H = {1: 396.0, 2: 330.0}


def cycles_to_hours(cycles) -> np.ndarray:
    return np.asarray(cycles, float) * CYCLE_S / 3600.0


# --------------------------------------------------------------------------------------------------- files

def _cycles_from_name(name: str) -> int:
    if "BreakIn" in name:
        return 0
    m = re.search(r"(\d+)Cycles", name)
    if not m:
        raise ValueError(f"no cycle count in {name!r}")
    return int(m.group(1))


def list_files(root: Path | None = None) -> pd.DataFrame:
    """One row per data file: kind (PC or EIS), stack, cycles, EIS reference and current density, size."""
    root = Path(root or DB3_DIR)
    rows = []
    for p in sorted(root.glob("Stack*/PolCurves/*.xlsx")):
        rows.append({"kind": "PC", "stack": int(p.parts[-3][-1]), "cycles": _cycles_from_name(p.name), "ref": "",
                     "j_A_cm2": np.nan, "file": p.relative_to(root).as_posix(), "bytes": p.stat().st_size})
    for p in sorted(root.glob("Stack*/EIS/*/*.xlsx")):
        m = re.fullmatch(r"Real_Ageing_EIS-(\w+?)-(\d)_(\d)\.xlsx", p.name)
        if not m:
            raise ValueError(f"unexpected EIS file name {p.name!r}")
        rows.append({"kind": "EIS", "stack": int(p.parts[-4][-1]), "cycles": _cycles_from_name(p.parts[-2]),
                     "ref": m.group(1), "j_A_cm2": float(f"{m.group(2)}.{m.group(3)}"),
                     "file": p.relative_to(root).as_posix(), "bytes": p.stat().st_size})
    if not rows:
        raise FileNotFoundError(f"no DB3 file under {root}")
    return pd.DataFrame(rows)


def read_operating_parameters(root: Path | None = None) -> pd.DataFrame:
    """Reference number -> temperature (C), air pressure (bar), air RH (%), air stoichiometry."""
    raw = pd.read_excel(Path(root or DB3_DIR) / "OperatingParameters.xlsx", header=None)
    if str(raw.iloc[0, 1]).strip() != "Temperature":
        raise ValueError("unexpected OperatingParameters layout")
    df = raw.iloc[2:, :5].copy()
    df.columns = ["ref", "T_C", "p_air_bar", "RH_air_pct", "stoich_air"]
    df["ref"] = df["ref"].astype(str)
    return df.astype({"T_C": float, "p_air_bar": float, "RH_air_pct": float, "stoich_air": float}).reset_index(drop=True)


# --------------------------------------------------------------------------------------------------- polarisation curves

PC_COLUMNS = ["Cmon_Current", "Cell1", "Cell10", "Cell15", "Cell24", "Minimum_Voltage", "Average_Voltage",
              "Maximum_Voltage"]


def read_pc(path: Path) -> pd.DataFrame:
    """One polarisation curve: j_A_cm2, the cell columns in mV, and branch (down to the lowest point, low, up)."""
    raw = pd.read_excel(path, header=None)
    if list(raw.iloc[1]) != PC_COLUMNS or str(raw.iloc[2, 0]) != "A/cm^2":
        raise ValueError(f"unexpected header in {Path(path).name}: {list(raw.iloc[1])}")
    df = raw.iloc[3:].astype(float).reset_index(drop=True)
    df.columns = ["j_A_cm2", "cell_1", "cell_10", "cell_15", "cell_24", "min_cell", "avg_cell", "max_cell"]
    i = int(df["j_A_cm2"].idxmin())
    df["branch"] = ["down"] * i + ["low"] + ["up"] * (len(df) - i - 1)
    return df


def pc_at(df: pd.DataFrame, column: str, j: float) -> tuple[float, float]:
    """Voltage of one column at current density j: mean of the down and up branches (linear interpolation, the lowest
    point shared), and the hysteresis down minus up."""
    vals = []
    for b in ("down", "up"):
        g = pd.concat([df[df["branch"] == b], df[df["branch"] == "low"]]).sort_values("j_A_cm2")
        jj, vv = g["j_A_cm2"].to_numpy(), g[column].to_numpy()
        if not jj[0] <= j <= jj[-1]:
            return np.nan, np.nan
        vals.append(float(np.interp(j, jj, vv)))
    return float(np.mean(vals)), vals[0] - vals[1]


def pc_table(root: Path | None = None, js=(0.1, 0.5, 1.0, 1.5)) -> pd.DataFrame:
    """Long table: stack, cycles, hours, column, j, voltage (mean of branches), hysteresis."""
    root = Path(root or DB3_DIR)
    rows = []
    for p in sorted(root.glob("Stack*/PolCurves/*.xlsx")):
        st, cyc = int(p.parts[-3][-1]), _cycles_from_name(p.name)
        df = read_pc(p)
        for col in ["cell_1", "cell_10", "cell_15", "cell_24", "min_cell", "avg_cell", "max_cell"]:
            for j in js:
                v, h = pc_at(df, col, j)
                rows.append({"stack": st, "cycles": cyc, "hours": float(cycles_to_hours(cyc)), "column": col,
                             "j_A_cm2": j, "V_mV": v, "hysteresis_mV": h})
    if not rows:
        raise FileNotFoundError(f"no DB3 polarisation curve under {root}")
    return pd.DataFrame(rows).sort_values(["stack", "column", "j_A_cm2", "cycles"]).reset_index(drop=True)


def rate_uV_h(v0_mV: float, v1_mV: float, c0: int, c1: int) -> float:
    """Voltage change per hour between two cycle counts, in uV/h (negative = loss)."""
    return (v1_mV - v0_mV) * 1e3 / float(cycles_to_hours(c1) - cycles_to_hours(c0))


# --------------------------------------------------------------------------------------------------- impedance

def read_eis(path: Path) -> dict:
    """One EIS file: {sheet label: DataFrame(f_Hz, zre_ohm, zim_ohm, quality, t_s, V, j_A_cm2)} for the whole stack
    and cells 1, 3, 5, 10, 15, 20, 22, 24."""
    sheets = pd.read_excel(path, sheet_name=None, header=0)
    if len(sheets) != len(EIS_SHEETS):
        raise ValueError(f"{Path(path).name}: {len(sheets)} sheets, expected {len(EIS_SHEETS)}")
    out = {}
    for label, (name, v) in zip(EIS_SHEETS, sheets.items()):
        if not str(v.columns[2]).startswith("Z_Re / Ohm") or not str(v.columns[3]).startswith("Z_Im / Ohm"):
            raise ValueError(f"{Path(path).name} {name}: unexpected columns {list(v.columns)}")
        d = v.iloc[:, 1:8].copy()
        d.columns = ["f_Hz", "zre_ohm", "zim_ohm", "quality", "t_s", "V", "j_A_cm2"]
        out[label] = d.astype(float).reset_index(drop=True)
    return out


def descending_branch(d: pd.DataFrame) -> pd.DataFrame:
    """The sweep from the highest frequency down to the lowest (the file first goes up from 107 Hz)."""
    i = int(d["f_Hz"].idxmax())
    return d.iloc[i:].reset_index(drop=True)


def zcpe_rc(w: np.ndarray, r: float, q: float, n: float) -> np.ndarray:
    """R in parallel with a CPE of admittance q (j w)^n."""
    return r / (1.0 + r * q * (1j * w) ** n)


def ecm_impedance(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """R0 + three R-CPE elements; p = [R0, R1, log10 Q1, n1, R2, log10 Q2, n2, R3, log10 Q3, n3]."""
    z = np.full(w.shape, p[0], complex)
    for k in range(3):
        r, lq, n = p[1 + 3 * k: 4 + 3 * k]
        z = z + zcpe_rc(w, r, 10.0 ** lq, n)
    return z


def fit_ecm(f_hz: np.ndarray, z: np.ndarray, starts: int = EIS_STARTS, seed: int = 0) -> dict:
    """Fit R0 + 3 R-CPE (the paper's circuit, Fig. 4) by complex least squares with relative weights, from several
    random starts. z in any unit; the result is in the same unit. Arcs are returned sorted by time constant:
    A (fastest, anode charge transfer), C (cathode charge transfer), mt (slowest, mass transport)."""
    w = 2 * np.pi * np.asarray(f_hz, float)
    z = np.asarray(z, complex)
    span = float(z.real.max() - z.real.min())
    rng = np.random.default_rng(seed)

    def res(p):
        e = (ecm_impedance(p, w) - z) / np.abs(z)
        return np.r_[e.real, e.imag]

    lb = [0.0] + [0.0, -12.0, 0.4] * 3
    ub = [np.inf] + [np.inf, 6.0, 1.0] * 3
    best = None
    for _ in range(starts):
        taus = np.sort(10 ** rng.uniform(-4, 0, 3))
        rs = rng.uniform(0.1, 1.0, 3) * span
        ns = rng.uniform(0.6, 0.95, 3)
        p0 = [max(z.real.min() * 0.95, 1e-12)]
        for r, t, n in zip(rs, taus, ns):
            p0 += [r, np.log10(t ** n / r), n]
        sol = least_squares(res, p0, bounds=(lb, ub), max_nfev=4000)
        if best is None or sol.cost < best.cost:
            best = sol
    p = best.x
    arcs = []
    for k in range(3):
        r, lq, n = p[1 + 3 * k: 4 + 3 * k]
        arcs.append((float((r * 10 ** lq) ** (1 / n)), float(r), float(n)))
    arcs.sort()
    out = {"R0": float(p[0]), "rms_rel": float(np.sqrt(np.mean(best.fun ** 2))), "points": int(w.size)}
    for name, (tau, r, n) in zip(("A", "C", "mt"), arcs):
        out.update({f"R_{name}": r, f"tau_{name}_s": tau, f"n_{name}": n})
    return out


def eis_points(d: pd.DataFrame, fmax_hz: float = EIS_FMAX_HZ, min_quality: float = EIS_MIN_QUALITY) -> pd.DataFrame:
    """Points used in fits: descending sweep, f <= fmax_hz, quality >= min_quality."""
    b = descending_branch(d)
    return b[(b["f_Hz"] <= fmax_hz) & (b["quality"] >= min_quality)].reset_index(drop=True)


def hfr_intercept(d: pd.DataFrame, fmax_hz: float = EIS_FMAX_HZ, min_quality: float = EIS_MIN_QUALITY) -> float:
    """Model-free HFR: real part where -Z_im reaches zero, extrapolated linearly from the two highest-frequency good
    points with -Z_im > 0 (NaN if fewer than two)."""
    b = eis_points(d, fmax_hz, min_quality)
    b = b[-b["zim_ohm"] > 0].sort_values("f_Hz", ascending=False).head(2)
    if len(b) < 2:
        return np.nan
    x, y = b["zre_ohm"].to_numpy(), -b["zim_ohm"].to_numpy()
    if y[1] == y[0]:
        return float(x[0])
    return float(x[0] - y[0] * (x[1] - x[0]) / (y[1] - y[0]))


def fit_file(path: Path, sheets=EIS_SHEETS, fmax_hz: float = EIS_FMAX_HZ, **kw) -> list[dict]:
    """Fit every sheet of one EIS file (points up to fmax_hz); values in mOhm (not per area)."""
    rows = []
    for label, d in read_eis(path).items():
        if label not in sheets:
            continue
        b = eis_points(d, fmax_hz)
        r = fit_ecm(b["f_Hz"].to_numpy(), (b["zre_ohm"] + 1j * b["zim_ohm"]).to_numpy() * 1e3, **kw)
        r.update({"sheet": str(label), "hfr_intercept_mohm": hfr_intercept(d, fmax_hz) * 1e3,
                  "j_measured_A_cm2": float(d["j_A_cm2"].median()), "R_low_f_mohm": float(b["zre_ohm"].iloc[-1] * 1e3)})
        rows.append(r)
    return rows


def area_from_paper(fits: pd.DataFrame) -> pd.DataFrame:
    """Table 2 entries next to ours (Rmt in mOhm per cell, at the paper's BoL cycle per cell and at EoT) and the
    ratio paper / ours, which is the active area in cm2 if both fits agree."""
    rows = []
    for (st, j), cells in PAPER_RMT.items():
        for c, (p_bol, p_eot) in cells.items():
            for when, cyc, pv in (("BoL", BOL_CYCLES[st][c], p_bol), ("EoT", EOT_CYCLES[st], p_eot)):
                m = (fits["stack"] == st) & (fits["j_A_cm2"] == j) & (fits["sheet"] == str(c)) & (fits["cycles"] == cyc)
                ours = float(fits.loc[m, "R_mt"].iloc[0]) if m.any() else np.nan
                rows.append({"stack": st, "j_A_cm2": j, "cell": c, "when": when, "cycles": cyc,
                             "paper_mohm_cm2": pv, "ours_mohm": ours, "ratio_cm2": pv / ours})
    return pd.DataFrame(rows)
