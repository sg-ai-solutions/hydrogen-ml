"""DA2: Open Catalyst 2022 (OC22) oxide catalysts, metadata only.

Source: Open Catalyst Project, Meta FAIR Chemistry, licence CC BY 4.0 (see README.md for the download). Paper: Tran et
al. 2023, ACS Catal. 13, 3066 (`tran_2023_oc22`). PBE+U, spin polarised; the IS2RE-total target is the total DFT
energy of the relaxed system, not an adsorption energy (the paper builds adsorption energies only for a re-run
subset), and there is no *NH.

Files (data/raw/DA2-oc22):
- `oc22_metadata.pkl`: dict system id -> bulk_id, miller_index, nads, traj_id, bulk_symbols, slab_sid,
  ads_symbols. Read with `hydrogen_ml.safe_pickle.safe_load` (plain data only).
- `is2res_total_train_val_test_lmdbs.tar.gz`: LMDB files of PyTorch Geometric Data objects (README_is2re_total.md:
  45,890 train, 2,624 val_id, 2,780 val_ood, 2,624 test_id, 2,650 test_ood), kept packed. Their values are pickled
  torch objects, which the safe reader refuses by design, so only the archive's member list is read here.
"""

from __future__ import annotations

from pathlib import Path

import tarfile

import pandas as pd

from .paths import PROCESSED, RAW
from .safe_pickle import safe_load

DA2_DIR = RAW / "DA2-oc22"
DA2_PROCESSED = PROCESSED / "DA2"
LMDB_TAR = DA2_DIR / "is2res_total_train_val_test_lmdbs.tar.gz"
README_COUNTS = {"train": 45_890, "val_id": 2_624, "val_ood": 2_780, "test_id": 2_624, "test_ood": 2_650}


def load_metadata(path: Path | None = None) -> pd.DataFrame:
    m = safe_load(Path(path) if path is not None else DA2_DIR / "oc22_metadata.pkl")
    df = pd.DataFrame.from_dict(m, orient="index")
    df.index.name = "sid"
    df["ads_symbols"] = df["ads_symbols"].fillna("")
    return df


def lmdb_files(path: Path | None = None) -> pd.DataFrame:
    """LMDB data files per split, from the archive's headers (names and sizes only, nothing extracted)."""
    path = Path(path) if path is not None else LMDB_TAR
    rows = []
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            name = m.name.rstrip("/")
            parts = name.split("/")
            if m.isfile() and parts[-1].startswith("data.") and parts[-1].endswith(".lmdb"):
                rows.append({"split": parts[-2], "file": parts[-1], "bytes": m.size})
    return pd.DataFrame(rows, columns=["split", "file", "bytes"])
