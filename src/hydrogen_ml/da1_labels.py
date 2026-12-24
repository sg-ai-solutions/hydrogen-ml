"""DA1 label checks: is each Mamun 2019 adsorption energy the label we think it is?

Uses the reader in `hydrogen_ml.da1`. Four checks, each a function:

1. Geometry, after the CatBench anomaly types (Moon et al. 2025, `moon_2025_catbench`, Table 4): did the metal slab
   change when the adsorbate was added (substrate displacement > 0.5 Angstrom), did NH split (N-H > 1.3 Angstrom,
   our pick) or did the adsorbate leave the surface (binding atom > 2.5 Angstrom from every metal atom, our pick)?
   TRAP found in this data: the empty slab ("star") and the adsorbate slab of one surface are often stored in different
   but equivalent settings (the in-plane cell drawn at 60 or 120 degrees, rotated or mirrored, the atoms in another
   order). A plain atom-by-atom or translation-only comparison then reports displacements of 2 to 3 Angstrom on
   slabs that did not move. `substrate_displacement` therefore tries the 24 in-plane rotations (multiples of
   30 degrees) and mirrors, then every translation that maps one atom onto an atom of the same element, and keeps
   the best match; each metal atom is compared with the nearest atom of the same element (periodic in-plane).
2. Lowest-site labels with and without flagged sites (how much the target moves).
3. Missing labels by structure type and element, near-duplicate sites (in `hydrogen_ml.da1`).
4. The N reference of the ammonia-decomposition volcano (`figures_catalysts.figure_volcano_window`).
   Hansgen et al. 2010 (`hansgen_2010_first`, Table 1, PW91, fcc(111)/hcp(0001), zero-coverage limit) give N binding energies Q_N(0) in kcal/mol with the
   atomic N reference and a volcano peak at Q_N(0) = 134 kcal/mol (their Fig. 1). DA1 gives E_N = E(N*) - E(*) -
   0.5 E(N2) at 1/4 ML with BEEF-vdW. On both scales a stronger bond is a lower E_N, so E_N = c - Q_N, with c
   absorbing half the N2 bond energy, the functional and the coverage. c is fitted on the pure metals present in
   both (slope fixed at -1; the free slope is reported as a check) and the peak is placed on the DA1 scale.
"""

from __future__ import annotations


import numpy as np
import pandas as pd

from . import da1 as D1

MOVED_TOL = 0.5  # Angstrom, CatBench substrate-displacement threshold (Moon et al. 2025, Table 4)
NH_SPLIT_TOL = 1.3  # Angstrom, N-H longer than this = dissociated (our pick; gas-phase NH is 1.04)
DESORBED_TOL = 2.5  # Angstrom, binding atom farther than this from every metal atom = desorbed (our pick)

KCAL_TO_EV = 0.0433641  # 1 kcal/mol in eV
# Hansgen, Vlachos and Chen 2010, Nat. Chem. 2, 484, Table 1: zero-coverage N binding energies, kcal/mol.
HANSGEN_QN0 = {"Pd": 110.1, "Pt": 107.4, "Ir": 117.3, "Ni": 122.3, "Rh": 125.4, "Co": 125.4, "Ru": 141.6,
               "Re": 152.0, "Mo": 154.3}
HANSGEN_PEAK_KCAL = 134.0  # volcano maximum, Hansgen 2010 Fig. 1 caption
# eV, half-width of the "near the optimum" window (our pick: twice the full width of about 0.5 eV that Norskov et al.
# 2009, p. 3, give for another reaction, methanation)
WINDOW_HALF = 0.5


def _rotation(theta: float, mirror: bool) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return r @ np.diag([1.0, -1.0, 1.0]) if mirror else r


SYM_OPS = [_rotation(np.deg2rad(30 * k), m) for k in range(12) for m in (False, True)]
_SHIFTS = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], float)


def min_image_dist(xa: np.ndarray, xb: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """For each row of xa, the distance to the nearest row of xb, periodic in the cell's first two vectors."""
    inv = np.linalg.inv(cell[:2, :2])
    d = xa[:, None, :] - xb[None, :, :]
    f = d[..., :2] @ inv
    f = f - np.round(f)
    f = f[:, :, None, :] + _SHIFTS[None, None]
    dxy = f @ cell[:2, :2]
    return np.sqrt((dxy ** 2).sum(-1) + d[..., None, 2] ** 2).min(axis=(1, 2))


def substrate_displacement(star_json: str, adslab_json: str) -> tuple[float, float]:
    """Largest and mean displacement (Angstrom) of the metal atoms between the empty slab and the adsorbate slab,
    after the best in-plane rotation or mirror and translation (see the module docstring). Each metal atom of the
    adsorbate slab is compared with the nearest atom of the same element in the transformed empty slab."""
    zs, xs, _ = D1.read_atoms(star_json)
    za, xa, ca = D1.read_atoms(adslab_json)
    metal = ~np.isin(za, (1, 7))
    zm, xm = za[metal], xa[metal]
    if sorted(zs.tolist()) != sorted(zm.tolist()):
        return np.inf, np.inf
    els, counts = np.unique(zs, return_counts=True)
    el0 = els[counts.argmin()]
    i0 = int(np.where(zs == el0)[0][0])
    rot = np.stack(SYM_OPS)                                    # (24, 3, 3)
    xr = np.einsum("kij,nj->kni", rot, xs)                     # star under each operation, (24, n, 3)
    targets = xm[zm == el0]                                    # where star atom i0 may land
    t = targets[None, :, :] - xr[:, i0, None, :]               # translations, (24, m, 3)
    cand = (xr[:, None, :, :] + t[:, :, None, :]).reshape(-1, len(zs), 3)  # (24 m, n, 3)
    inv = np.linalg.inv(ca[:2, :2])
    disp = np.empty((len(cand), len(zm)))
    for el in els:
        a, b = xm[zm == el], cand[:, zs == el]                 # (na, 3), (K, nb, 3)
        d = a[None, :, None, :] - b[:, None, :, :]             # (K, na, nb, 3)
        f = d[..., :2] @ inv
        f = f - np.round(f)
        f = f[..., None, :] + _SHIFTS                          # (K, na, nb, 9, 2)
        dxy = f @ ca[:2, :2]
        r = np.sqrt((dxy ** 2).sum(-1) + d[..., None, 2] ** 2).min(axis=(2, 3))  # (K, na)
        disp[:, zm == el] = r
    k = int(disp.max(axis=1).argmin())
    return float(disp[k].max()), float(disp[k].mean())


def nh_bond(atoms_json: str) -> float:
    """Shortest N-H distance (periodic in-plane), NaN if the slab has no N or no H."""
    z, x, cell = D1.read_atoms(atoms_json)
    n, h = x[z == 7], x[z == 1]
    if len(n) == 0 or len(h) == 0:
        return np.nan
    return float(min_image_dist(n, h, cell).min())


def geometry_checks(raw: dict, sites: pd.DataFrame) -> pd.DataFrame:
    """One row per site of `sites` (from `da1.site_table`): substrate displacement, N-H bond and the three flags."""
    index = {}
    for key in raw:
        surface, _, prod = D1.split_key(key)
        m = D1._PRODUCT.fullmatch(prod)
        if m:
            index[(surface, m.group(1), int(m.group(2) or 0))] = key
    rows = []
    for s in sites.itertuples(index=False):
        entry = raw[index[(s.surface, s.ads, s.site_n)]]["raw"]
        adslab = entry[D1.ADS_KEY[s.ads]]["atoms_json"]
        dmax, dmean = substrate_displacement(entry["star"]["atoms_json"], adslab)
        rows.append({"surface": s.surface, "ads": s.ads, "site_n": s.site_n, "disp_max": dmax, "disp_mean": dmean,
                     "d_NH": nh_bond(adslab) if s.ads == "NH" else np.nan})
    g = pd.DataFrame(rows).merge(sites[["surface", "ads", "site_n", "dmin"]], on=["surface", "ads", "site_n"])
    g["moved"] = g.disp_max > MOVED_TOL
    g["split"] = g.d_NH > NH_SPLIT_TOL
    g["desorbed"] = g.dmin > DESORBED_TOL
    g["flagged"] = g.moved | g.split | g.desorbed
    return g


def lowest_with_flags(sites: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Lowest site per (adsorbate, surface), whether that site is flagged, and the lowest unflagged site
    (E_min_kept, NaN when every site is flagged) with the shift it brings (eV, >= 0)."""
    s = sites.merge(checks[["surface", "ads", "site_n", "disp_max", "flagged"]], on=["surface", "ads", "site_n"])
    best = D1.best_sites(s)
    best = best.merge(s[["ads", "surface", "site_n", "disp_max", "flagged"]].rename(columns={"site_n": "best_site_n"}),
                      on=["ads", "surface", "best_site_n"])
    kept = s[~s.flagged].groupby(["ads", "surface"]).E.min().rename("E_min_kept").reset_index()
    best = best.merge(kept, on=["ads", "surface"], how="left")
    best["shift"] = best.E_min_kept - best.E_min
    return best


def flag_summary(checks: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """Per adsorbate: sites, flagged sites by type, lowest-site labels that come from a flagged site, surfaces with
    no unflagged site, and the median and largest label shift among the labels that change."""
    rows = []
    for ads, g in checks.groupby("ads"):
        b = best[best.ads == ads]
        ch = b[b["shift"] > 1e-9]
        rows.append({"ads": ads, "sites": len(g), "moved": int(g.moved.sum()), "split": int(g.split.sum()),
                     "desorbed": int(g.desorbed.sum()), "disp_median": float(g.disp_max.median()),
                     "disp_p99": float(g.disp_max.quantile(0.99)), "surfaces": len(b),
                     "lowest_flagged": int(b.flagged.sum()), "no_unflagged_site": int(b.E_min_kept.isna().sum()),
                     "labels_changed": len(ch), "shift_median": float(ch["shift"].median()) if len(ch) else 0.0,
                     "shift_max": float(ch["shift"].max()) if len(ch) else 0.0})
    return pd.DataFrame(rows)


def missingness(best: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Labelled share of the design surfaces per structure type and adsorbate (NH only on its 16-metal subset is
    not separated here: see `da1.infer_metal_subset`)."""
    rows = []
    for stype, e in expected.groupby("stype"):
        row = {"stype": stype, "expected": len(e)}
        for ads in sorted(best.ads.unique()):
            row[f"n_{ads}"] = int(e.surface.isin(best[best.ads == ads].surface).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def n_reference(best: pd.DataFrame, qn0: dict | None = None, peak_kcal: float = HANSGEN_PEAK_KCAL) -> dict:
    """Place the Hansgen 2010 volcano on the DA1 E_N scale (module docstring, check 4). `best` holds lowest N sites
    (column E_min, ads 'N', stype 'A1' for pure metals named '<El>12')."""
    qn0 = HANSGEN_QN0 if qn0 is None else qn0
    pure = best[(best.ads == "N") & (best.stype == "A1")].assign(metal=lambda d: d.surface.str[:-2])
    pure = pure.set_index("metal").E_min
    t = pd.DataFrame({"metal": list(qn0), "QN0_kcal": list(qn0.values())})
    t["QN0_eV"] = t.QN0_kcal * KCAL_TO_EV
    t["E_N_DA1"] = t.metal.map(pure)
    h = t.dropna(subset=["E_N_DA1"])
    t["offset"] = t.E_N_DA1 + t.QN0_eV
    c = float(h.E_N_DA1.add(h.QN0_eV).mean())
    c_sd = float(h.E_N_DA1.add(h.QN0_eV).std(ddof=1))
    slope, intercept = np.polyfit(h.QN0_eV, h.E_N_DA1, 1)
    peak_ev = peak_kcal * KCAL_TO_EV
    t["E_N_pred"] = c - t.QN0_eV
    return {"table": t, "n_metals": len(h), "offset": c, "offset_sd": c_sd,
            "peak_da1": c - peak_ev, "free_slope": float(slope), "free_intercept": float(intercept),
            "peak_da1_free": float(intercept + slope * peak_ev),
            "r": float(np.corrcoef(h.QN0_eV, h.E_N_DA1)[0, 1]),
            "missing": t.metal[t.E_N_DA1.isna()].tolist()}


PRECIOUS = ("Ru", "Os", "Rh", "Ir", "Pd", "Pt", "Re", "Au", "Ag")  # platinum-group metals, Re, Au, Ag (our grouping)


def window_counts(best: pd.DataFrame, peak: float, half: float = WINDOW_HALF, column: str = "E_min") -> dict:
    """How many surfaces have their lowest N label within peak +/- half, and how many of those contain no
    platinum-group metal, Re, Au or Ag."""
    b = best[(best.ads == "N")].dropna(subset=[column])
    w = b[column].between(peak - half, peak + half)
    cheap = ~b.surface.map(lambda s: any(e in PRECIOUS for e, _ in D1.parse_composition(s)))
    return {"surfaces": len(b), "in_window": int(w.sum()), "share": float(w.mean()),
            "in_window_no_precious": int((w & cheap).sum()),
            "by_stype": b[w].stype.value_counts().to_dict()}


# --- error by the way the label was made (after the benchmark) -----------------------------------------------------
LABEL_GROUPS = ("all", "label replaced", "label not replaced", "no hollow site", "hollow site stored", "clean label")


def label_group_masks(flags: pd.DataFrame, surfaces, ads: str = "N") -> dict:
    """Boolean masks over `surfaces` (names): label replaced = the lowest site was dropped because its slab moved and
    the lowest site left took its place; no hollow site = no hollow site is stored for this surface and adsorbate;
    clean label = neither. flags: lowest_sites_flags (columns ads, surface, flagged, E_min_kept, has_hollow)."""
    f = flags[flags.ads == ads].set_index("surface").loc[list(surfaces)]
    replaced = (f.flagged.astype(bool) & f.E_min_kept.notna()).to_numpy()
    no_hollow = ~f.has_hollow.astype(bool).to_numpy()
    return {"all": np.ones(len(f), bool), "label replaced": replaced, "label not replaced": ~replaced,
            "no hollow site": no_hollow, "hollow site stored": ~no_hollow, "clean label": ~replaced & ~no_hollow}


def error_by_label_group(pred: pd.DataFrame, flags: pd.DataFrame, ads: str = "N") -> pd.DataFrame:
    """Error of one model (one row per surface: surface, y, yhat) for each group of labels."""
    e = np.abs(pred.yhat.to_numpy(float) - pred.y.to_numpy(float))
    rows = []
    for name, m in label_group_masks(flags, pred.surface, ads).items():
        rows.append({"group": name, "n": int(m.sum()), "MAE": e[m].mean(), "median_error": np.median(e[m]),
                     "n_over_1eV": int((e[m] > 1).sum()), "n_over_2eV": int((e[m] > 2).sum()), "max_error": e[m].max()})
    return pd.DataFrame(rows)
