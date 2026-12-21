"""DB5: Loughborough PEM fuel-cell system fault windows (Mao, Jackson and Dunnett).

Source: Mao L., Jackson L., Dunnett S. (2016) Data for 'fault diagnosis of practical polymer electrolyte
membrane (PEM) fuel cell system with data-driven approaches', Loughborough University, doi
10.17028/rd.lboro.4009959.v1, licence CC BY-NC 4.0. Paper: Mao et al. 2017, Fuel Cells 17(2) 247-258, doi
10.1002/fuce.201600139 (key `mao_2016_faultdiagnosis`). NC licence: the data are not included in this repository; no figure or table
row from these data without the authors' written consent.

What the files hold (checked against the data):
- Two 7-Zip archives. "sensor measurement.7z": 61 old-format Excel files (.xls) named "normal state k",
  "unknown state k" and "faulty state k" (25, 25 and 11), plus a .docx giving the 20 column names (below).
  "diagnostic results.7z": the authors' two selected features per window and principal direction
  (Results.xlsx) and a one-line .docx.
- Each .xls has one sheet of 20 columns, one row per sample, no header and no time column. The paper says 1 Hz
  and 300 samples per window, but the files hold 101 to 13,901 rows. There is no stack voltage and no error
  indicator column: the class comes from the file name only, and the two fault types are not marked.
- 4 normal and 7 unknown files are exact copies of other files of the same class (`find_duplicates`), so there
  are 21 normal, 18 unknown and 11 faulty distinct windows. The authors' Results.xlsx holds 21 normal, 20 unknown
  and 11 faulty feature columns.
- The paper defines normal = constant load without fault, unknown = transient load without fault, faulty =
  transient load with a fault flagged by the system (membrane drying out, hydrogen supply issue). Classes are
  therefore tied to the load by construction (Mao et al. 2017 p. 7; the pitfall of Aubras et al. 2021).

The question here is how far the load current alone goes: window features of the current only, classified with
leave-one-window-out cross-validation, next to the paper's in-sample rates (Table 4, KPCA + SVD features:
100 %, 80 % and 81.8 % correct for normal, unknown and faulty).
"""

from __future__ import annotations

import io
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DB5_DIR = RAW / "DB5-fault-loughborough"
DB5_PROCESSED = PROCESSED / "DB5"
SENSOR_ARCHIVE = "sensor measurement.7z"
RESULTS_ARCHIVE = "diagnostic results.7z"
FIGSHARE_MD5 = {"sensor measurement.7z": "750f0526ba9a7379dc5fe8c8b7ea0ff0",
                "diagnostic results.7z": "bd45c6cf948c386633e306b42ee23973"}

# Column order from "sensor information in excel file.docx" (units from the paper's Table 1; not in the files).
COLUMNS = (
    "anode_out_p_1", "anode_out_p_2", "cathode_out_p_1", "cathode_out_p_2", "current", "anode_flow",
    "anode_in_p_1", "anode_in_p_2", "cathode_air_flow", "cathode_in_p_1", "cathode_stoich", "cathode_out_T_2",
    "cathode_in_T_2", "cathode_out_T_1", "cathode_in_T_1", "water_in_p_2", "water_in_p_1", "water_flow_2",
    "water_flow_1", "water_in_T",
)
# Set by the controller from the load: the current itself, the reactant flows and the stoichiometry computed
# from them (paper p. 3). The "not set by the load" feature set leaves these four out.
LOAD_LINKED = ("current", "anode_flow", "cathode_air_flow", "cathode_stoich")
CLASSES = ("normal", "unknown", "faulty")
ZERO_A = 1.0   # current at or below 1 A counts as "stack off" (our pick; the logged current is in whole amperes)
STEP_A = 5.0   # a sample-to-sample current change above 5 A counts as a load step (our pick)

MAO_2017_N = {"normal": 25, "unknown": 25, "faulty": 11}
# Table 4 (KPCA, SVD-selected features, averaged over 4 principal directions), in-sample; text p. 9.
MAO_2017_TABLE4 = {"normal": 1.00, "unknown": 0.80, "faulty": 0.818}
# Tables 2 and 3: two random feature pairs, same protocol (text p. 9).
MAO_2017_RANDOM = ({"normal": 0.88, "unknown": 0.20, "faulty": 0.363}, {"normal": 0.84, "unknown": 0.28, "faulty": 0.545})

TASKS = ("3 classes", "normal vs faulty", "faulty vs unknown", "healthy vs faulty")


# --- reading ------------------------------------------------------------------------------------------------
def read_archive(path: Path | str) -> dict[str, bytes]:
    """All files of a .7z archive as {name inside the archive: bytes}; extracted in a temporary folder."""
    import py7zr

    out = {}
    with tempfile.TemporaryDirectory() as tmp, py7zr.SevenZipFile(path, mode="r") as z:
        z.extractall(path=tmp)
        for p in sorted(Path(tmp).rglob("*")):
            if p.is_file() and not p.is_symlink():
                out[p.relative_to(tmp).as_posix()] = p.read_bytes()
    return out


def parse_name(name: str) -> tuple[str, int] | None:
    """'sensor measurement/faulty state 10.xls' -> ('faulty', 10); None for other files."""
    m = re.search(r"(normal|unknown|faulty) state (\d+)\.xls$", name)
    return (m.group(1), int(m.group(2))) if m else None


def read_windows(path: Path | str | None = None) -> dict[tuple[str, int], pd.DataFrame]:
    """The 61 sensor windows, keyed (class, number), columns COLUMNS, in class order then number."""
    path = Path(path) if path is not None else DB5_DIR / SENSOR_ARCHIVE
    files = read_archive(path)
    out = {}
    for name, b in files.items():
        key = parse_name(name)
        if key is None:
            continue
        d = pd.read_excel(io.BytesIO(b), header=None, sheet_name=0)
        if d.shape[1] != len(COLUMNS):
            raise ValueError(f"{name}: {d.shape[1]} columns, expected {len(COLUMNS)}")
        d.columns = list(COLUMNS)
        out[key] = d.astype(float)
    return dict(sorted(out.items(), key=lambda kv: (CLASSES.index(kv[0][0]), kv[0][1])))


def read_authors_results(path: Path | str | None = None) -> pd.DataFrame:
    """Results.xlsx: one row per principal direction and class with the number of feature columns (cases)."""
    path = Path(path) if path is not None else DB5_DIR / RESULTS_ARCHIVE
    files = read_archive(path)
    name = next(n for n in files if n.endswith("Results.xlsx"))
    x = pd.read_excel(io.BytesIO(files[name]), header=None, sheet_name=0)
    lab = x[0].map(lambda v: v if isinstance(v, str) else "").tolist()
    rows, direction = [], None
    for i, s in enumerate(lab):
        if "principal direction" in s:
            direction = s.split()[0]
        m = re.match(r"(normal|unknown|faulty) state features", s)
        if m:
            block = x.iloc[i + 1:i + 3].T.dropna()
            rows.append({"direction": direction, "cls": m.group(1), "cases": len(block),
                         "duplicate_cases": int(block.round(12).duplicated().sum())})
    return pd.DataFrame(rows)


# --- windows ------------------------------------------------------------------------------------------------
def find_duplicates(windows: dict) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """(kept, copy) pairs of windows with identical values; the lower-numbered one is kept."""
    keys = list(windows)
    pairs, seen = [], set()
    for i, a in enumerate(keys):
        if a in seen:
            continue
        A = windows[a].to_numpy()
        for b in keys[i + 1:]:
            B = windows[b].to_numpy()
            if b not in seen and A.shape == B.shape and np.array_equal(A, B, equal_nan=True):
                pairs.append((a, b))
                seen.add(b)
    return pairs


def current_features(current) -> dict:
    """Window features of the load current alone."""
    i = np.asarray(current, float)
    di = np.abs(np.diff(i)) if len(i) > 1 else np.zeros(1)
    return {"I_mean": i.mean(), "I_std": i.std(), "I_min": i.min(), "I_max": i.max(),
            "I_zero_share": float((i <= ZERO_A).mean()), "I_steps_per_100": 100.0 * float((di > STEP_A).sum()) / len(i),
            "I_max_step": float(di.max())}


def window_table(windows: dict, duplicates=None) -> pd.DataFrame:
    """One row per window: class, number, rows, copy flag, current features, mean and SD of every sensor."""
    copies = {b for _, b in (duplicates if duplicates is not None else find_duplicates(windows))}
    rows = []
    for (cls, k), d in windows.items():
        r = {"cls": cls, "k": k, "n_rows": len(d), "copy": (cls, k) in copies}
        r.update(current_features(d["current"]))
        r.update({f"{c}_mean": float(d[c].mean()) for c in COLUMNS})
        r.update({f"{c}_sd": float(d[c].std()) for c in COLUMNS})
        rows.append(r)
    return pd.DataFrame(rows)


def feature_sets(table: pd.DataFrame) -> dict[str, list[str]]:
    cur = [c for c in table.columns if c.startswith("I_")]
    sens = [f"{c}_{s}" for s in ("mean", "sd") for c in COLUMNS if f"{c}_{s}" in table.columns]
    nonload = [c for c in sens if not any(c.startswith(l + "_") for l in LOAD_LINKED)]
    return {"load current only": cur, "window length only": ["n_rows"], "all 20 sensors": sens,
            "sensors not set by the load": nonload}


# --- classification -----------------------------------------------------------------------------------------
def make_model(name: str):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    if name == "one threshold":
        return DecisionTreeClassifier(max_depth=1, random_state=0)
    if name == "logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    if name == "random forest":
        return RandomForestClassifier(n_estimators=300, random_state=0)
    raise ValueError(name)


MODELS = ("one threshold", "logistic regression", "random forest")


def task_labels(cls, task: str) -> tuple[np.ndarray, np.ndarray]:
    """(mask of windows in the task, label per kept window). Unknown counts as healthy, as in the paper."""
    cls = np.asarray(cls, dtype=object)
    if task == "3 classes":
        return np.ones(len(cls), bool), cls
    if task == "normal vs faulty":
        m = np.isin(cls, ["normal", "faulty"])
        return m, cls[m]
    if task == "faulty vs unknown":
        m = np.isin(cls, ["unknown", "faulty"])
        return m, cls[m]
    if task == "healthy vs faulty":
        return np.ones(len(cls), bool), np.where(cls == "faulty", "faulty", "healthy").astype(object)
    raise ValueError(task)


def evaluate(table: pd.DataFrame, task: str, features: list[str], model: str, in_sample: bool = False) -> dict:
    """Leave-one-window-out (or in-sample) predictions; accuracy, balanced accuracy and recall per class."""
    from sklearn.model_selection import LeaveOneOut, cross_val_predict

    m, y = task_labels(table["cls"], task)
    X = table.loc[m, features].to_numpy(float)
    if in_sample:
        p = make_model(model).fit(X, y).predict(X)
    else:
        p = cross_val_predict(make_model(model), X, y, cv=LeaveOneOut())
    rec = {c: float((p[y == c] == c).mean()) for c in sorted(set(y))}
    out = {"task": task, "model": model, "n": int(len(y)), "accuracy": float((p == y).mean()),
           "balanced_accuracy": float(np.mean(list(rec.values())))}
    out.update({f"recall_{c}": v for c, v in rec.items()})
    return out


def confound_table(table: pd.DataFrame, tasks=TASKS, models=MODELS, sets: dict | None = None) -> pd.DataFrame:
    """Every task x feature set x model, leave-one-window-out."""
    sets = sets if sets is not None else feature_sets(table)
    rows = []
    for t in tasks:
        for fs, cols in sets.items():
            for mo in models:
                r = evaluate(table, t, cols, mo)
                r["features"] = fs
                rows.append(r)
    cols = ["task", "features", "model", "n", "accuracy", "balanced_accuracy"]
    df = pd.DataFrame(rows)
    return df[cols + [c for c in df.columns if c.startswith("recall_")]]
