"""DA3: Open Catalyst 2020 (OC20) per-adsorbate trajectories of *H, *N and *NH: readers.

Source: Open Catalyst Project, Meta FAIR Chemistry (download links and md5 from the fairchem docs, see
README.md), licence CC BY 4.0. Paper: Chanussot et al. 2021, ACS Catal. 11, 6059
(`chanussot_2021_oc20`). VASP, RPBE, no spin polarisation.

Files (data/raw/DA3-oc20):
- `1.tar`, `74.tar`, `77.tar`: one tar per adsorbate id (1 = *H, 74 = *NH, 77 = *N, from the mapping file).
  Despite the name the files are GZIP-compressed tars (they start with 1f 8b), so they are read as streams
  (mode "r|*": any compression, one pass, no seeking). Members are "<id>/<id>/random<sid>.extxyz.xz": one
  xz-compressed extended-XYZ relaxation trajectory per adsorbate+slab system; each tar also holds
  "<id>/system.txt", one line "system_id,reference_energy" per system (fairchem docs: the energy that references the
  system to the bare slab + gas references, i.e. adsorption energy = trajectory energy - reference_energy). They
  are read in memory, member by member; nothing is extracted to disk.
- `oc20_data_mapping.pkl`: dict system id -> bulk_id, ads_id, bulk_mpid, bulk_symbols, ads_symbols,
  miller_index, shift, top, adsorption_site, class (0 intermetallic, 1 metalloid, 2 non-metal, 3 halide),
  anomaly (0 none, 1 adsorbate dissociated, 2 adsorbate desorbed, 3 surface changed, 4 wrong CHCOH placement; codes
  of the fairchem documentation, "OC20 mappings") and
  split (train, val_is, val_oos_ads, val_oos_bulk, val_oos_ads_bulk and the five test splits).
- `mapping_adslab_slab.pkl`: dict adsorbate+slab system id -> clean slab id.
Both pickles are read with `hydrogen_ml.safe_pickle.safe_load` (plain data only).
"""

from __future__ import annotations

import lzma
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW
from .safe_pickle import safe_load

DA3_DIR = RAW / "DA3-oc20"
DA3_PROCESSED = PROCESSED / "DA3"
TARS = {1: "1.tar", 74: "74.tar", 77: "77.tar"}
ADS_SYMBOL = {1: "*H", 74: "*NH", 77: "*N"}
MEMBER = re.compile(r"^(\d+)/(\d+)/(random\d+)\.extxyz\.xz$")
MAX_MEMBER_BYTES = 50_000_000  # refuse any compressed member larger than this (our pick; real ones are ~0.1 MB)
CLASS_NAMES = {0: "intermetallic", 1: "metalloid", 2: "non-metal", 3: "halide"}
ANOMALY_NAMES = {0: "none", 1: "adsorbate dissociated", 2: "adsorbate desorbed", 3: "surface changed",
                 4: "wrong CHCOH placement"}


def load_mapping(path: Path | None = None) -> pd.DataFrame:
    m = safe_load(Path(path) if path is not None else DA3_DIR / "oc20_data_mapping.pkl")
    df = pd.DataFrame.from_dict(m, orient="index")
    df.index.name = "sid"
    return df


def load_adslab_slab(path: Path | None = None) -> dict:
    return safe_load(Path(path) if path is not None else DA3_DIR / "mapping_adslab_slab.pkl")


def tar_members(path: Path) -> pd.DataFrame:
    """Names and sizes of the trajectory files in one tar (headers only)."""
    rows = []
    with tarfile.open(path, "r|*") as tf:
        for m in tf:
            if m.isdir():
                continue
            g = MEMBER.match(m.name)
            rows.append({"member": m.name, "bytes": m.size, "is_file": m.isfile(),
                         "sid": g.group(3) if g else None, "ads_id": int(g.group(1)) if g else None})
    return pd.DataFrame(rows)


_PAIR = re.compile(r'(\w+)=("([^"]*)"|\S+)')


def _parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v in ("T", "True"):
        return True
    if v in ("F", "False"):
        return False
    return v


def parse_extxyz(text: str) -> list[dict]:
    """Frames of an extended-XYZ text: natoms, the comment-line key=value pairs (`info`) and the per-atom columns
    named in Properties (species as str, R as float, I as int, L as bool)."""
    lines = text.splitlines()
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].strip())
        info = {}
        for k, full, quoted in _PAIR.findall(lines[i + 1]):
            info[k] = quoted if full.startswith('"') else _parse_value(full)
        spec = str(info.get("Properties", "species:S:1:pos:R:3")).split(":")
        cols = [(spec[j], spec[j + 1], int(spec[j + 2])) for j in range(0, len(spec), 3)]
        rows = [lines[i + 2 + a].split() for a in range(n)]
        arrays, c0 = {}, 0
        for name, kind, width in cols:
            block = [r[c0:c0 + width] for r in rows]
            if kind == "S":
                arr = np.array([b for b in block])
            elif kind == "R":
                arr = np.array(block, dtype=float)
            elif kind == "I":
                arr = np.array(block, dtype=int)
            elif kind == "L":
                arr = np.array([[x in ("T", "True") for x in b] for b in block])
            else:
                raise ValueError(f"unknown column kind {kind}")
            arrays[name] = arr[:, 0] if width == 1 else arr
            c0 += width
        frames.append({"natoms": n, "info": info, "arrays": arrays})
        i += 2 + n
    return frames


def _read_checked(tf: tarfile.TarFile, m: tarfile.TarInfo) -> list[dict]:
    if not m.isfile() or not MEMBER.match(m.name) or m.size > MAX_MEMBER_BYTES:
        raise ValueError(f"refused member {m.name}")
    raw = tf.extractfile(m).read()
    return parse_extxyz(lzma.decompress(raw).decode("utf-8"))


def read_member(tf: tarfile.TarFile, name: str) -> list[dict]:
    """One member of a tar opened for random access (plain tars only)."""
    return _read_checked(tf, tf.getmember(name))


def read_members(path: Path, names, ads_id: int | None = None) -> tuple[dict, pd.Series | None]:
    """Parsed trajectories of the named members, in one streaming pass over a (possibly compressed) tar. With
    `ads_id`, also the reference energies of "<ads_id>/system.txt" (None if the tar has no such file)."""
    want = set(names)
    out, ref = {}, None
    sys_name = f"{ads_id}/system.txt" if ads_id is not None else None
    with tarfile.open(path, "r|*") as tf:
        for m in tf:
            if m.name in want:
                out[m.name] = _read_checked(tf, m)
            elif sys_name is not None and m.name == sys_name and m.isfile() and m.size <= MAX_MEMBER_BYTES:
                ref = parse_system_txt(tf.extractfile(m).read().decode("utf-8"))
    missing = want - set(out)
    if missing:
        raise KeyError(f"{len(missing)} members not found, e.g. {sorted(missing)[:3]}")
    return out, ref


def parse_system_txt(text: str) -> pd.Series:
    """system.txt lines "system_id,reference_energy" -> Series of reference energies (eV) indexed by system id."""
    ids, vals = [], []
    for line in text.lstrip("\ufeff").splitlines():
        if not line.strip():
            continue
        sid, e = line.split(",")[:2]
        ids.append(sid.strip())
        vals.append(float(e))
    return pd.Series(vals, index=pd.Index(ids, name="sid"), name="E_ref")


def trajectory_summary(frames: list[dict]) -> dict:
    """First and last energy, number of frames and atoms, adsorbate atoms (tags == 2 when tags are stored),
    largest force on free atoms in the last frame."""
    first, last = frames[0], frames[-1]
    energy_key = next((k for k in ("energy", "free_energy") if k in last["info"]), None)
    arr = last["arrays"]
    out = {"n_frames": len(frames), "natoms": last["natoms"], "energy_key": energy_key,
           "E_first": first["info"].get(energy_key) if energy_key else np.nan,
           "E_last": last["info"].get(energy_key) if energy_key else np.nan,
           "info_keys": ",".join(sorted(last["info"])), "array_keys": ",".join(sorted(arr))}
    if "tags" in arr:
        out["n_ads_atoms"] = int((arr["tags"] == 2).sum())
        out["n_surface_atoms"] = int((arr["tags"] == 1).sum())
    if "forces" in arr:
        f = np.linalg.norm(arr["forces"], axis=1)
        free = np.ones(len(f), dtype=bool)
        if "move_mask" in arr:  # ASE writes move_mask True for atoms (or components) that may move
            mm = np.asarray(arr["move_mask"], dtype=bool)
            free = mm if mm.ndim == 1 else mm.all(axis=1)
        out["fmax_last"] = float(f[free].max()) if free.any() else float(f.max())
    return out
