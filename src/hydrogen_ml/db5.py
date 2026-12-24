"""DB5: voltage responses of two PEM fuel cells in three states of health.

Source: D'Silva G. (2025) AC Voltage Response Data, University College London, Mendeley Data v1, doi
10.17632/pn95bsbhv9.1, licence CC BY 4.0 (key `dsilva_2025_acdata`). Paper: D'Silva, Mahmood, Jervis and Zhou 2025,
iScience 28(9), 113350, doi 10.1016/j.isci.2025.113350 (`dsilva_2025_generalized`); their code: Zenodo 16734066.

From the paper: two membrane electrode assemblies (MEA 1, MEA 2) of the same in-house design, 25 cm2, 60 C, both held
at 400 mA/cm2 in every state, so the load does not give the state away. States: normal, air starvation (cathode
stoichiometry 1.5 instead of 3.0) and drying (inlet gases at about 40 C instead of 52.5 C). In each state and MEA a
current signal of several frequencies is applied 200 times (4 s, then 4 s of rest) and the cell voltage is logged at
10 kHz. Files, by the authors' code: one csv per state and MEA, one response per row, 40,001 voltages, then the label.

The question is how much of a high accuracy survives a test on the other cell. The same classifiers are scored with (1) a
random 80:20 split inside one MEA, as in most papers, (2) the last 20 % of the responses of that MEA as the test,
because the 200 responses of a state are recorded one after the other, and (3) training on one MEA and testing on the
other.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DB5_DIR = RAW / "DB5-ucl-fault-responses"
DB5_PROCESSED = PROCESSED / "DB5"
DATA_ZIP = "AC Voltage Responses.zip"
DATA_SHA256 = "1411849e6e7dc7841e6b537eb0f80faaea694f6ff9510212dee304ef8d77ed18"

STATES = ("normal", "starvation", "drying")
RATE_HZ = 10_000
BLOCK = 10  # samples averaged into one: 10 kHz -> 1 kHz
SEEDS = tuple(range(10))
TEST_SHARE = 0.2
RAW_TAGS = {"PSTAT": "instrument", "DATE": "date", "TIME": "time"}  # header tags of the raw Gamry files


# --- reading ------------------------------------------------------------------------------------------------

def sha256(path: Path | str, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def label_file(name: str) -> tuple[int, str] | None:
    """(MEA, state) from a file name such as 'New_MEA_Drying_Voltage_Response.csv'; None for any other file."""
    low = Path(name).name.lower()
    state = next((s for s in STATES if s in low), None)
    if state is None or not low.endswith(".csv") or low.startswith("._"):
        return None
    return (2 if re.search(r"new|mea[ _-]?2", low) else 1), state


def list_files(zip_path: Path | None = None) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zip_path or DB5_DIR / DATA_ZIP) as z:
        for i in z.infolist():
            got = label_file(i.filename)
            if got:
                rows.append({"file": i.filename, "mea": got[0], "state": got[1], "bytes": i.file_size})
    d = pd.DataFrame(rows, columns=["file", "mea", "state", "bytes"])
    return d.sort_values(["mea", "state"], key=lambda c: c.map(STATES.index) if c.name == "state" else c).reset_index(drop=True)


def raw_headers(zip_path: Path | None = None, lines: int = 80) -> pd.DataFrame:
    """One row per raw recording (.DTA files of the Gamry potentiostat), from the first lines of each file only: folder,
    file, instrument (name that the instrument wrote, with its serial number), date and time of the recording."""
    rows = []
    with zipfile.ZipFile(zip_path or DB5_DIR / DATA_ZIP) as z:
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1]
            if not base.lower().endswith(".dta") or base.startswith("._"):
                continue
            row = {"folder": name.rsplit("/", 1)[0], "file": base}
            with z.open(name) as raw:
                for line in islice(io.TextIOWrapper(raw, encoding="latin-1"), lines):
                    tag, *rest = line.rstrip("\r\n").split("\t")
                    if tag in RAW_TAGS and len(rest) > 1:
                        row[RAW_TAGS[tag]] = rest[1].strip()
            rows.append(row)
    return pd.DataFrame(rows, columns=["folder", "file", *RAW_TAGS.values()])


def block_mean(v: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Means of consecutive blocks along the last axis; a remainder at the end is left out."""
    n = v.shape[-1] // block
    return v[..., : n * block].reshape(*v.shape[:-1], n, block).mean(axis=-1)


def read_responses(zip_path: Path | None = None, block: int = BLOCK) -> tuple[np.ndarray, pd.DataFrame]:
    """(X, table): voltages (V) averaged over blocks, one row per response; table: mea, state, order, label, first_V."""
    zip_path = zip_path or DB5_DIR / DATA_ZIP
    X, rows = [], []
    with zipfile.ZipFile(zip_path) as z:
        for f in list_files(zip_path).itertuples():
            with z.open(f.file) as raw:
                for k, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8-sig")):
                    if not line.strip():
                        continue
                    v = np.array(line.split(","), dtype=np.float64)
                    X.append(block_mean(v[:-1], block).astype(np.float32))
                    rows.append({"mea": f.mea, "state": f.state, "order": k, "label": v[-1], "samples": len(v) - 1,
                                 "first_V": v[0], "mean_V": v[:-1].mean(), "sd_mV": v[:-1].std() * 1000})
    return np.vstack(X), pd.DataFrame(rows)


# --- inputs -----------------------------------------------------------------------------------------------------

def inputs(X: np.ndarray, kind: str) -> np.ndarray:
    """'from start': minus the first value, as the authors do. 'shape': zero mean and unit SD, so that neither the
    level of a cell nor the size of its response is left, only the form."""
    if kind == "from start":
        return X - X[:, :1]
    if kind == "shape":
        c = X - X.mean(axis=1, keepdims=True)
        return c / c.std(axis=1, keepdims=True)
    raise ValueError(f"unknown inputs {kind!r}")


INPUTS = ("from start", "shape")


def models(seed: int = 0) -> dict:
    """The authors' two support vector machines (default settings) and a random forest."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC

    return {"linear SVM": SVC(kernel="linear"), "RBF SVM": SVC(kernel="rbf"),
            "random forest": RandomForestClassifier(300, max_features="sqrt", random_state=seed, n_jobs=-1)}


# --- splits -------------------------------------------------------------------------------------------------------

def random_split(T: pd.DataFrame, mea: int, seed: int, test_share: float = TEST_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """Random test_share of the responses of each state of one MEA."""
    rng = np.random.default_rng(seed)
    te = []
    for s in STATES:
        idx = np.nonzero(((T["mea"] == mea) & (T["state"] == s)).to_numpy())[0]
        te.append(rng.permutation(idx)[: int(round(len(idx) * test_share))])
    te = np.sort(np.concatenate(te))
    return np.setdiff1d(np.nonzero((T["mea"] == mea).to_numpy())[0], te), te


def time_split(T: pd.DataFrame, mea: int, test_share: float = TEST_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """The last test_share of the responses of each state of one MEA, in file order."""
    tr, te = [], []
    for s in STATES:
        g = T[(T["mea"] == mea) & (T["state"] == s)].sort_values("order")
        k = len(g) - int(round(len(g) * test_share))
        tr.append(g.index[:k])
        te.append(g.index[k:])
    return np.concatenate(tr), np.concatenate(te)


def other_cell(T: pd.DataFrame, train_mea: int, n_new: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Train on one MEA, plus the first n_new responses per state of the other; test on the rest of the other."""
    tr = [np.nonzero((T["mea"] == train_mea).to_numpy())[0]]
    te = []
    for s in STATES:
        g = T[(T["mea"] != train_mea) & (T["state"] == s)].sort_values("order")
        tr.append(g.index[:n_new])
        te.append(g.index[n_new:])
    return np.concatenate(tr).astype(int), np.concatenate(te).astype(int)


def evaluate(X: np.ndarray, T: pd.DataFrame, tr, te, model) -> dict:
    """Accuracy, recall per state and the share of the most frequent answer on the test responses."""
    y = T["state"].to_numpy()
    p = model.fit(X[tr], y[tr]).predict(X[te])
    t = y[te]
    return {"n_train": len(tr), "n_test": len(te), "accuracy": float((p == t).mean()),
            **{f"recall_{s}": float((p[t == s] == s).mean()) for s in STATES},
            "most_given": str(pd.Series(p).mode()[0]), "most_given_share": float(pd.Series(p).value_counts(normalize=True).iloc[0])}


def split_table(X: np.ndarray, T: pd.DataFrame, kinds=INPUTS, seeds=SEEDS) -> pd.DataFrame:
    """Every model, input and split. Random splits: one row per seed."""
    rows = []
    for kind in kinds:
        Z = inputs(X, kind)
        for name in models():
            for mea in (1, 2):
                base = {"inputs": kind, "model": name, "train_mea": mea}
                for s in seeds:
                    tr, te = random_split(T, mea, s)
                    rows.append({**base, "split": "random 20 %, same cell", "seed": s, **evaluate(Z, T, tr, te, models(s)[name])})
                tr, te = time_split(T, mea)
                rows.append({**base, "split": "last 20 %, same cell", "seed": 0, **evaluate(Z, T, tr, te, models()[name])})
                tr, te = other_cell(T, mea)
                rows.append({**base, "split": "other cell", "seed": 0, **evaluate(Z, T, tr, te, models()[name])})
    return pd.DataFrame(rows)


def new_cell_labels(X: np.ndarray, T: pd.DataFrame, n_new=(0, 1, 5, 10, 20, 40), kinds=INPUTS) -> pd.DataFrame:
    """Accuracy on the other cell when its first n_new responses per state join the training set."""
    rows = []
    for kind in kinds:
        Z = inputs(X, kind)
        for name in models():
            for mea in (1, 2):
                for n in n_new:
                    tr, te = other_cell(T, mea, n)
                    if len(te) == 0:
                        continue
                    rows.append({"inputs": kind, "model": name, "train_mea": mea, "n_new_per_state": n,
                                 **evaluate(Z, T, tr, te, models()[name])})
    return pd.DataFrame(rows)


def neighbour_check(X: np.ndarray, T: pd.DataFrame, kind: str = "from start") -> pd.DataFrame:
    """Are successive responses alike? RMS difference (mV) between neighbours in the file, and between random pairs."""
    Z = inputs(X, kind) * 1000
    rng = np.random.default_rng(0)
    rows = []
    for (mea, s), g in T.groupby(["mea", "state"], sort=False):
        i = g.sort_values("order").index.to_numpy()
        a, b = rng.permutation(i), rng.permutation(i)
        ok = a != b
        rows.append({"mea": mea, "state": s, "n": len(i),
                     "next_rms_mV": float(np.sqrt(((Z[i[1:]] - Z[i[:-1]]) ** 2).mean(axis=1)).mean()),
                     "random_rms_mV": float(np.sqrt(((Z[a[ok]] - Z[b[ok]]) ** 2).mean(axis=1)).mean()),
                     "drift_first_to_last_mV": float((g["mean_V"].iloc[-10:].mean() - g["mean_V"].iloc[:10].mean()) * 1000)})
    return pd.DataFrame(rows)
