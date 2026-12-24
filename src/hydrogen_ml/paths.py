"""Folder layout of the project: data/, data/raw, data/processed and figures/ under the repository root."""

import os
from pathlib import Path

# The folder that holds data/ and figures/: HYDROGEN_ML_ROOT if set, otherwise the clone this file sits in.
ROOT = Path(os.environ.get("HYDROGEN_ML_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
FIGURES = ROOT / "figures"
