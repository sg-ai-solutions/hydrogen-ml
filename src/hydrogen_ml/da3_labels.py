"""DA3 labels: OC20 adsorption energies of *H, *N and *NH, one row per relaxation.

Uses the readers of `hydrogen_ml.da3`.

1. `extract_tar`: one streaming pass (tarfile mode "r|*") over a per-adsorbate tar. Each trajectory member is
   decompressed in memory; only the frame count is scanned for every frame, and only the first and the last frame
   are parsed (`hydrogen_ml.da3.parse_extxyz`), so no frame or structure is kept. Per relaxation: number of frames,
   first and last total energy, fmax of the free atoms in the last frame (`hydrogen_ml.da3.trajectory_summary`) and a
   few geometry numbers (see `frame_geometry`). "<id>/system.txt" gives the reference energies. With
   workers > 1 the decompression and scan run in spawned processes (`pool_works` checks first that a pool starts;
   on a 3,000-member synthetic *NH tar: 38 s serial, 13 s with 4 workers).
2. `attach_reference`: E_ads = E_last - E_ref and E_ads_first = E_first - E_ref (fairchem docs; E_ref references
   the system to the clean slab and the gas-phase atoms, H and N from H2 and N2, Chanussot et al. 2021 SI Table 5).
3. `load_inputs` / `systems_table`: the mapping fields of the three adsorbates (read only through
   `hydrogen_ml.safe_pickle`), the adsorbate-slab -> clean-slab id, and grouping keys: bulk id, reduced composition,
   sorted element set, element pair (unary and binary bulks only, comparable with the DA1 alloy pairs), surface
   key (bulk, Miller index, shift, top) and repeats (same slab, other site).
4. `label_table` / `add_flags`: flags and the `usable` mask; `filter_counts` gives the counts at each step.
5. `lowest_sites`: lowest-energy site per (adsorbate, slab) among usable systems, the per-surface target that
   corresponds to the DA1 label, next to the lowest over all labelled sites.

Thresholds:
- FMAX_TOL = 0.05 eV/A: OC20 excludes systems whose final fmax is above it from IS2RE (Chanussot 2021, SI Fig. 8).
- Z_TOL = 4: robust z-score (median and 1.4826 x MAD per adsorbate, over converged systems with anomaly 0)
  beyond which a label is "extreme" (our pick).
- E_ADS_ABS_MAX = 10 eV: |E_ads| above it is "implausible" for a single H, N or NH on a surface with H2/N2 gas
  references; it points to a wrong reference or a broken calculation (our pick).
- Geometry cross-checks, reported but not used in `usable` (the mapping's anomaly code is the filter):
  DESORBED_TOL = 2.5 A and NH_SPLIT_TOL = 1.3 A (the DA1 picks of `hydrogen_ml.da1_labels`), SLAB_MOVED_TOL = 1.0 A
  (largest displacement of a free slab atom between the first and the last frame, our pick).
"""

from __future__ import annotations

import lzma
import math
import re
import tarfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import da3 as D3
from .safe_pickle import safe_load

FMAX_TOL = 0.05  # eV/A, OC20 IS2RE convergence cut (Chanussot 2021, SI Fig. 8)
Z_TOL = 4.0  # robust z-score beyond which a label is extreme (our pick)
E_ADS_ABS_MAX = 10.0  # eV, |E_ads| above this is implausible (our pick)
DESORBED_TOL = 2.5  # A, adsorbate farther than this from every slab atom (as DA1, our pick)
NH_SPLIT_TOL = 1.3  # A, N-H longer than this (as DA1, our pick; gas-phase NH is 1.04 A)
SLAB_MOVED_TOL = 1.0  # A, largest free slab atom displacement over the relaxation (our pick)

ADS_IDS = tuple(D3.TARS)  # 1 *H, 74 *NH, 77 *N
SHORT = {1: "H", 74: "NH", 77: "N"}  # file-name suffixes and DA1 names
SPIN_METALS = frozenset({"Fe", "Co", "Ni", "Mn"})  # magnetic in reality; OC20 has no spin at all
# The 37 metals of the Mamun 2019 design (DA1), read from the keys of MamunHighT2019_adsorption.json.
DA1_METALS = ("Ag", "Al", "Au", "Bi", "Cd", "Co", "Cr", "Cu", "Fe", "Ga", "Hf", "Hg", "In", "Ir", "La", "Mn", "Mo",
              "Nb", "Ni", "Os", "Pb", "Pd", "Pt", "Re", "Rh", "Ru", "Sc", "Sn", "Ta", "Tc", "Ti", "Tl", "V", "W", "Y",
              "Zn", "Zr")

TRAJ_COLUMNS = ["sid", "ads_id", "member", "bytes", "n_frames", "natoms", "natoms_first", "energy_key", "E_first",
                "E_last", "fmax_last", "n_ads_atoms", "n_surface_atoms", "slab_disp_max", "ads_disp_max",
                "ads_slab_dmin", "ads_height", "d_NH", "error"]

_SHIFTS27 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
_FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")


# --- 1. trajectories ------------------------------------------------------------------------------------------

def _lattice(info: dict) -> np.ndarray | None:
    lat = info.get("Lattice")
    if lat is None:
        return None
    a = np.array(str(lat).split(), dtype=float)
    return a.reshape(3, 3) if a.size == 9 else None


def _mic_norm(d: np.ndarray, cell: np.ndarray | None) -> np.ndarray:
    """Length of displacement vectors d (..., 3) under the minimum-image convention of `cell` (rows = vectors)."""
    if cell is None or abs(np.linalg.det(cell)) < 1e-9:
        return np.linalg.norm(d, axis=-1)
    f = d @ np.linalg.inv(cell)
    f = f - np.round(f)
    c = (f[..., None, :] + _SHIFTS27) @ cell
    return np.sqrt((c ** 2).sum(-1)).min(-1)


def frame_geometry(first: dict, last: dict) -> dict:
    """Geometry numbers from the first and last parsed frames (OC20 tags: 0 fixed slab, 1 surface, 2 adsorbate).
    slab_disp_max: largest displacement of a free slab atom over the relaxation; ads_disp_max: same for the
    adsorbate; ads_slab_dmin: shortest adsorbate-slab distance in the last frame; ads_height: lowest adsorbate atom
    minus highest slab atom (z, last frame; negative = below the top slab atom); d_NH: N-H distance (NH only).
    All in Angstrom, NaN where the tags or positions are missing."""
    out = dict.fromkeys(["slab_disp_max", "ads_disp_max", "ads_slab_dmin", "ads_height", "d_NH"], np.nan)
    a0, a1 = first["arrays"], last["arrays"]
    if "tags" not in a1 or "pos" not in a1:
        return out
    tags, x1 = np.asarray(a1["tags"]), np.asarray(a1["pos"], dtype=float)
    cell = _lattice(last["info"])
    ads, slab = tags == 2, tags != 2
    same = first["natoms"] == last["natoms"] and "pos" in a0
    if same:
        d = _mic_norm(x1 - np.asarray(a0["pos"], dtype=float), cell)
        free = np.ones(len(d), dtype=bool)
        if "move_mask" in a1:
            mm = np.asarray(a1["move_mask"], dtype=bool)
            free = mm if mm.ndim == 1 else mm.all(axis=1)
        if (slab & free).any():
            out["slab_disp_max"] = float(d[slab & free].max())
        if ads.any():
            out["ads_disp_max"] = float(d[ads].max())
    if ads.any() and slab.any():
        dd = _mic_norm(x1[ads][:, None, :] - x1[slab][None, :, :], cell)
        out["ads_slab_dmin"] = float(dd.min())
        out["ads_height"] = float(x1[ads, 2].min() - x1[slab, 2].max())
    sp = np.asarray(a1.get("species", []))
    if ads.sum() == 2 and sorted(sp[ads].tolist()) == ["H", "N"]:
        n, h = x1[ads & (sp == "N")][0], x1[ads & (sp == "H")][0]
        out["d_NH"] = float(_mic_norm(h - n, cell))
    return out


def scan_trajectory(text: str) -> dict:
    """Summary of one extended-XYZ trajectory without parsing every frame: the frames are counted from their atom
    counts, then only the first and the last frame are parsed."""
    lines = text.split("\n")
    i, n_lines, starts = 0, len(lines), []
    while i < n_lines:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        n = int(s)
        if i + 2 + n > n_lines:
            raise ValueError(f"truncated frame at line {i}")
        starts.append((i, n))
        i += 2 + n
    if not starts:
        raise ValueError("no frame")
    (i0, n0), (i1, n1) = starts[0], starts[-1]
    first = D3.parse_extxyz("\n".join(lines[i0:i0 + 2 + n0]))[0]
    last = D3.parse_extxyz("\n".join(lines[i1:i1 + 2 + n1]))[0]
    out = D3.trajectory_summary([first, last])
    out["n_frames"] = len(starts)
    out["natoms_first"] = n0
    for k in ("info_keys", "array_keys"):
        out.pop(k, None)
    out.update(frame_geometry(first, last))
    return out


def _scan_member(name: str, size: int, data: bytes) -> dict:
    """One trajectory member (xz-compressed bytes) -> its summary row; errors are recorded, not raised."""
    g = D3.MEMBER.match(name)
    row = {"sid": g.group(3), "ads_id": int(g.group(1)), "member": name, "bytes": size}
    try:
        row.update(scan_trajectory(lzma.decompress(data).decode("utf-8")))
    except Exception as e:  # keep going: one broken member must not stop the pass
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    return row


def pool_works(workers: int) -> bool:
    """True if a pool of `workers` spawned processes can run `scan_trajectory` here (checked on a tiny input)."""
    if workers <= 1:
        return False
    tiny = ('2\nLattice="5 0 0 0 5 0 0 0 20" Properties=species:S:1:pos:R:3:tags:I:1:forces:R:3 energy=-1.0 '
            'pbc="T T T"\nPt 0 0 10 1 0 0 0\nH 0 0 11.5 2 0 0 0.01\n')
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            return ex.submit(_scan_member, "1/1/random0.extxyz.xz", 0, lzma.compress(tiny.encode())).result(
                timeout=120)["E_last"] == -1.0
    except Exception:
        return False


def extract_tar(path: Path, ads_id: int, report_every: int = 0, workers: int = 1) -> dict:
    """One streaming pass over a per-adsorbate OC20 tar (any compression).

    Returns {"trajectories": DataFrame (TRAJ_COLUMNS, one row per trajectory member, in tar order; `error` is set
    and the numbers left empty when a member cannot be read), "ref": Series of system.txt reference energies or
    None, "skipped": DataFrame of the other members (name, bytes, reason), "seconds": wall time}.
    Members larger than hydrogen_ml.da3.MAX_MEMBER_BYTES are refused, not read. With workers > 1 the members are
    decompressed and scanned in that many spawned processes while this process reads the tar; at most
    4 x workers members are in flight, so memory stays small."""
    t0 = time.perf_counter()
    rows, skipped, ref = [], [], None
    sys_name = f"{ads_id}/system.txt"
    ex = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else None
    pending: deque = deque()

    def _collect(row):
        rows.append(row)
        if report_every and len(rows) % report_every == 0:
            print(f"  {Path(path).name}: {len(rows):,} trajectories, {time.perf_counter() - t0:.0f} s", flush=True)

    try:
        with tarfile.open(path, "r|*") as tf:
            for m in tf:
                if m.isdir():
                    continue
                if m.name == sys_name and m.isfile() and m.size <= D3.MAX_MEMBER_BYTES:
                    if ref is not None:
                        raise ValueError(f"two {sys_name} in {path}")
                    ref = D3.parse_system_txt(tf.extractfile(m).read().decode("utf-8"))
                    continue
                g = D3.MEMBER.match(m.name)
                if g is None or not m.isfile():
                    skipped.append({"member": m.name, "bytes": m.size, "reason": "not a trajectory"})
                    continue
                if m.size > D3.MAX_MEMBER_BYTES:
                    _collect({"sid": g.group(3), "ads_id": int(g.group(1)), "member": m.name, "bytes": m.size,
                              "error": "too large"})
                    continue
                data = tf.extractfile(m).read()
                if ex is None:
                    _collect(_scan_member(m.name, m.size, data))
                else:
                    pending.append(ex.submit(_scan_member, m.name, m.size, data))
                    while len(pending) >= 4 * workers:
                        _collect(pending.popleft().result())
            while pending:
                _collect(pending.popleft().result())
    finally:
        if ex is not None:
            ex.shutdown(cancel_futures=True)
    traj = pd.DataFrame(rows).reindex(columns=TRAJ_COLUMNS)
    traj["error"] = traj["error"].astype(object).where(traj["error"].notna(), None)
    return {"trajectories": traj, "ref": ref,
            "skipped": pd.DataFrame(skipped, columns=["member", "bytes", "reason"]),
            "seconds": time.perf_counter() - t0}


def attach_reference(traj: pd.DataFrame, ref: pd.Series | None) -> pd.DataFrame:
    """Add E_ref (NaN where system.txt has no line for the system), E_ads = E_last - E_ref and
    E_ads_first = E_first - E_ref. Duplicated system ids in system.txt raise."""
    out = traj.copy()
    if ref is None:
        ref = pd.Series(dtype=float, name="E_ref")
    if ref.index.duplicated().any():
        raise ValueError(f"{int(ref.index.duplicated().sum())} duplicated ids in system.txt")
    out["E_ref"] = out["sid"].map(ref).astype(float)
    out["E_ads"] = out["E_last"].astype(float) - out["E_ref"]
    out["E_ads_first"] = out["E_first"].astype(float) - out["E_ref"]
    return out


# --- 2. mapping and grouping keys -----------------------------------------------------------------------------

def load_inputs(map_path: Path, slab_path: Path | None = None, ads_ids=ADS_IDS) -> tuple[pd.DataFrame, dict]:
    """The mapping rows of the chosen adsorbates (same layout as `hydrogen_ml.da3.load_mapping`) and the adsorbate-slab
    -> slab ids of those systems. Both pickles are read with `hydrogen_ml.safe_pickle.safe_load` and filtered before
    any DataFrame is built, to keep memory low."""
    want = set(ads_ids)
    m = safe_load(Path(map_path))
    sub = {k: v for k, v in m.items() if v.get("ads_id") in want}
    del m
    df = pd.DataFrame.from_dict(sub, orient="index")
    df.index.name = "sid"
    slab = {}
    if slab_path is not None:
        s = safe_load(Path(slab_path))
        slab = {k: s[k] for k in df.index if k in s}
        del s
    return df, slab


def composition_keys(formula: str) -> dict:
    """'Te4Pb4' -> reduced composition 'PbTe', element set 'Pb-Te', 2 elements. Elements in alphabetical order,
    counts divided by their greatest common divisor, count 1 not written."""
    parts = _FORMULA.findall(formula)
    if not parts or "".join(e + n for e, n in parts) != formula:
        raise ValueError(f"unexpected formula {formula!r}")
    counts: dict[str, int] = {}
    for e, n in parts:
        counts[e] = counts.get(e, 0) + (int(n) if n else 1)
    g = reduce(math.gcd, counts.values())
    els = sorted(counts)
    comp = "".join(f"{e}{counts[e] // g if counts[e] // g > 1 else ''}" for e in els)
    return {"composition": comp, "elements": "-".join(els), "n_elements": len(els)}


def systems_table(mapping: pd.DataFrame, slab: dict | None = None, ads_ids=ADS_IDS) -> pd.DataFrame:
    """One row per mapping system of the chosen adsorbates, with names, grouping keys and repeat counts.
    `mapping` is the DataFrame of `hydrogen_ml.da3.load_mapping` or `load_inputs` (index = system id)."""
    df = mapping[mapping.ads_id.isin(list(ads_ids))].copy()
    df["ads"] = df.ads_id.map(D3.ADS_SYMBOL)
    df["class_name"] = df["class"].map(D3.CLASS_NAMES)
    df["anomaly_name"] = df["anomaly"].map(D3.ANOMALY_NAMES)
    keys = pd.DataFrame([composition_keys(f) for f in df.bulk_symbols], index=df.index)
    df = df.join(keys)
    df["element_pair"] = df.elements.where(df.n_elements <= 2)
    df["has_spin_metal"] = df.elements.map(lambda s: bool(set(s.split("-")) & SPIN_METALS))
    df["miller"] = df.miller_index.map(lambda t: "(" + ",".join(str(int(v)) for v in t) + ")")
    df["shift"] = df["shift"].astype(float)
    df["top"] = df["top"].astype(bool)
    site = df.adsorption_site.map(lambda s: tuple(float(v) for v in s[0]) if len(s) else (np.nan,) * 3)
    xyz = np.array(site.tolist(), dtype=float).reshape(-1, 3)
    df["site_x"], df["site_y"], df["site_z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    df = df.drop(columns=["adsorption_site", "miller_index"])
    df["surface_key"] = (df.bulk_id.astype(str) + "|" + df.miller + "|" + df["shift"].map(lambda v: f"{v:.4f}")
                         + "|" + df.top.map({True: "T", False: "F"}))
    slab = slab or {}
    df["slab_sid"] = pd.Series([slab.get(k) for k in df.index], index=df.index, dtype=object)
    df["n_sites_slab"] = df.groupby(["ads", "surface_key"]).ads_id.transform("size")
    df["slab_repeat"] = df.n_sites_slab > 1
    df["repeat_dup"] = df.duplicated(["ads", "surface_key"])  # all but the first site of a slab
    return df


# --- 3. flags -------------------------------------------------------------------------------------------------

def robust_z(values: pd.Series, reference: pd.Series) -> pd.Series:
    """(value - median) / (1.4826 MAD), median and MAD taken over `reference`."""
    ref = reference.dropna()
    med = ref.median()
    scale = 1.4826 * (ref - med).abs().median()
    return (values - med) / scale if scale > 0 else pd.Series(np.nan, index=values.index)


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flags on a label table (rows of `systems_table` joined with `attach_reference` output)."""
    out = df.copy()
    out["in_tar"] = out.n_frames.notna() | out.error.notna()
    out["parsed"] = out.n_frames.notna() & out.error.isna()
    out["has_ref"] = out.E_ref.notna()
    out["has_label"] = out.parsed & out.has_ref & out.E_ads.notna()
    out["converged"] = (out.fmax_last <= FMAX_TOL).fillna(False).astype(bool)
    out["anomaly_ok"] = out.anomaly.eq(0)
    out["z"] = np.nan
    for a, g in out.groupby("ads"):
        clean = g.E_ads[g.has_label & g.converged & g.anomaly_ok]
        out.loc[g.index, "z"] = robust_z(g.E_ads, clean)
    out["extreme"] = (out.z.abs() > Z_TOL).fillna(False).astype(bool)
    out["implausible"] = (out.E_ads.abs() > E_ADS_ABS_MAX).fillna(False).astype(bool)
    out["geo_desorbed"] = (out.ads_slab_dmin > DESORBED_TOL).fillna(False).astype(bool)
    out["geo_split"] = (out.d_NH > NH_SPLIT_TOL).fillna(False).astype(bool)
    out["geo_slab_moved"] = (out.slab_disp_max > SLAB_MOVED_TOL).fillna(False).astype(bool)
    out["usable"] = out.has_label & out.converged & out.anomaly_ok & ~out.implausible & ~out.extreme
    return out


def label_table(systems: pd.DataFrame, traj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join trajectories (with references) onto the systems and add flags. Returns (labels, orphans): orphans are
    trajectories whose system id is not among `systems` or whose adsorbate id disagrees with the mapping.
    A system id seen twice in the tars keeps its first row (the others go to orphans with reason 'duplicate')."""
    t = traj.copy()
    dup = t.duplicated("sid")
    known = t.sid.isin(systems.index)
    ok_ads = known & (t.ads_id.to_numpy() == systems.ads_id.reindex(t.sid).to_numpy())
    reason = np.where(dup, "duplicate", np.where(~known, "not in mapping", np.where(~ok_ads, "adsorbate id differs",
                                                                                    "")))
    orphans = t[reason != ""].assign(reason=reason[reason != ""])
    t = t[reason == ""].set_index("sid").drop(columns=["ads_id"])
    lab = systems.join(t, how="left")
    return add_flags(lab), orphans


FILTER_STEPS = [
    ("mapping", None),
    ("train or val split", "trainval"),
    ("in a tar", "in_tar"),
    ("trajectory read", "parsed"),
    ("reference energy", "has_ref"),
    ("converged (fmax <= 0.05)", "converged"),
    ("anomaly 0", "anomaly_ok"),
    (f"|E_ads| <= {E_ADS_ABS_MAX:g} eV", "not_implausible"),
    (f"|z| <= {Z_TOL:g}", "not_extreme"),
]


def filter_counts(labels: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Systems left after each filter step, applied in the order of FILTER_STEPS, per adsorbate (and per `by`)."""
    d = labels.assign(trainval=~labels.split.str.startswith("test"), not_implausible=~labels.implausible,
                      not_extreme=~labels.extreme)
    keys = ["ads"] + ([by] if by else [])
    rows = []
    for k, g in d.groupby(keys):
        mask = pd.Series(True, index=g.index)
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for name, col in FILTER_STEPS:
            if col is not None:
                mask &= g[col]
            row[name] = int(mask.sum())
        rows.append(row)
    return pd.DataFrame(rows)


# --- 4. per-surface target ------------------------------------------------------------------------------------

def lowest_sites(labels: pd.DataFrame, key: str = "surface_key") -> pd.DataFrame:
    """Lowest E_ads per (adsorbate, slab): over all labelled sites (E_min_all) and over usable sites (E_min, the
    target). Also how many sites each slab has, whether the overall lowest site was flagged, whether dropping the
    flagged sites changes the label and by how much, and whether the slab's sites sit in more than one split."""
    lab = labels[labels.has_label].rename_axis("sid").reset_index()
    if lab.empty:
        return pd.DataFrame()
    grp = ["ads", key]
    first_cols = ["bulk_id", "bulk_mpid", "bulk_symbols", "composition", "elements", "n_elements", "element_pair",
                  "class_name", "has_spin_metal", "miller", "shift", "top", "slab_sid"]
    first_cols = [c for c in first_cols if c in lab and c != key]
    base = lab.groupby(grp).agg(**{c: (c, "first") for c in first_cols}, n_sites=("sid", "size"),
                                n_usable=("usable", "sum"), n_splits=("split", "nunique"))
    i_all = lab.groupby(grp).E_ads.idxmin()
    a = lab.loc[i_all.values, grp + ["sid", "E_ads", "usable", "split"]].set_index(grp)
    a.columns = ["sid_min_all", "E_min_all", "min_all_usable", "split_min_all"]
    kept = lab[lab.usable]
    i_k = kept.groupby(grp).E_ads.idxmin()
    k = kept.loc[i_k.values, grp + ["sid", "E_ads", "split"]].set_index(grp)
    k.columns = ["sid_min", "E_min", "split"]
    out = base.join(a).join(k)
    out["lowest_flagged"] = ~out.min_all_usable.astype(bool)
    out["label_changed"] = out.sid_min.notna() & (out.sid_min != out.sid_min_all)
    out["label_shift"] = out.E_min - out.E_min_all
    return out.drop(columns=["min_all_usable"]).reset_index()
