"""DA1: Mamun et al. 2019 bimetallic alloy adsorption energies, CatBench copy: reader and helpers.

Source: CatBench Benchmark Dataset Collection, Zenodo record 17157086 (doi 10.5281/zenodo.17157086), Moon, Sung and
Han 2025, licence CC BY 4.0; file `MamunHighT2019_adsorption.json`. Original data: Mamun et al. 2019, Sci. Data 6,
76, doi 10.1038/s41597-019-0080-z (key `mamun_2019_alloys`), Catalysis-Hub pubId MamunHighT2019. CatBench paper:
`moon_2025_catbench`. Quantum ESPRESSO, BEEF-vdW, 3-layer 2 x 2 slabs (12 metal atoms), coverage 0.25, spin only
for alloys with Fe, Co, Ni or Mn (Mamun 2019 p. 3).

What the file holds (checked against the data):
- One JSON object, one entry per reaction, keyed "<surface>_<reaction>", e.g. "Pt9Ti3_0.5H2(g) + * -> H*".
  Each entry: `raw` (the empty slab "star", the gas references and the adsorbate slab, each with its
  stoichiometric factor `stoi`, its DFT total energy `energy_ref` in eV and the structure as an ASE database
  JSON string `atoms_json`), `ref_ads_eng` (the reaction energy, eV) and `adsorbate_indices`.
- ref_ads_eng = sum(stoi * energy_ref) over `raw`, i.e. E(adslab) - E(slab) - sum of gas references, with
  H* from 0.5 H2, N* from 0.5 N2 and NH* from 0.5 N2 + 0.5 H2 (Mamun 2019 Table 1).
- One entry per site: "H*" is the first site, "H*_1", "H*_2"... are the other sites tried on the same slab
  (same slab energy). Site labels (top, bridge, hollow) are not stored; `site_geometry` recovers the number of
  metal atoms the adsorbate binds to from the relaxed positions.
- "2H*", "2N*" (H2 + 2* -> 2H*, ...) are derived reactions: almost all are exactly twice an H* value. They are
  not used.
"""

from __future__ import annotations

import hashlib
import json
import re
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

DA1_DIR = RAW / "DA1-mamun2019-catbench"
DA1_FILE = "MamunHighT2019_adsorption.json"
DA1_PROCESSED = PROCESSED / "DA1"
ZENODO_MD5 = "8a208683009546b4d0f9821113ab1cc6"

ADSORBATES = ("H", "N", "NH")
ADS_KEY = {"H": "Hstar", "N": "Nstar", "NH": "NHstar"}  # name of the adsorbate slab inside `raw`
SPIN_METALS = frozenset({"Fe", "Co", "Ni", "Mn"})  # spin-polarised in Mamun 2019 (p. 3)

# Mamun 2019 Table 5 (p. 5), "this work" column, pure metals, eV.
MAMUN_TABLE5 = {
    "H": {"Pt": -0.31, "Pd": -0.29, "Re": -0.51, "Rh": -0.28, "Ir": -0.16, "Ag": 0.34, "Cu": -0.05},
    "N": {"Pd": 1.06, "Re": -1.33, "Pt": 0.78, "Ir": 0.34, "Rh": 0.05, "Au": 2.80, "Ru": -0.65, "Ag": 3.11,
          "Cu": 1.50},
}

_PRODUCT = re.compile(r"(H|N|NH)\*(?:_(\d+))?")
_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d+)")
COORD_TOL = 1.15  # metal atoms within 1.15 x the shortest adsorbate-metal distance count as bonded (our pick)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_raw(path: Path | None = None) -> dict:
    """The CatBench JSON as a dict (about 45,000 entries, 195 MB)."""
    path = Path(path) if path is not None else DA1_DIR / DA1_FILE
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_key(key: str) -> tuple[str, str, str]:
    """'Pt9Ti3_0.5H2(g) + * -> H*_1' -> ('Pt9Ti3', '0.5H2(g) + * -> H*_1', 'H*_1')."""
    surface, reaction = key.split("_", 1)
    return surface, reaction, reaction.split("->")[-1].strip()


def reaction_energy(entry: dict) -> float:
    """Recompute the reaction energy from the parts in `raw` (must equal `ref_ads_eng`)."""
    return float(sum(p["stoi"] * p["energy_ref"] for p in entry["raw"].values()))


def reaction_table(raw: dict) -> pd.DataFrame:
    """One row per entry: surface, reaction, product, the stored and recomputed energies."""
    rows = []
    for key, entry in raw.items():
        surface, reaction, prod = split_key(key)
        rows.append({"key": key, "surface": surface, "reaction": reaction, "product": prod,
                     "product_base": prod.split("_")[0], "E": float(entry["ref_ads_eng"]),
                     "E_recomputed": reaction_energy(entry), "n_parts": len(entry["raw"])})
    return pd.DataFrame(rows)


def parse_composition(surface: str) -> list[tuple[str, int]]:
    """'Pt9Ti3' -> [('Pt', 9), ('Ti', 3)]; raises if the name is not elements with counts summing to 12."""
    parts = [(e, int(n)) for e, n in _ELEMENT.findall(surface)]
    if "".join(f"{e}{n}" for e, n in parts) != surface or sum(n for _, n in parts) != 12:
        raise ValueError(f"unexpected surface name {surface!r}")
    return parts


def structure_type(comp: list[tuple[str, int]]) -> str:
    """A1 (pure fcc), L1_2 (A3B) or L1_0 (AB), from the counts in the 12-atom slab."""
    counts = sorted(n for _, n in comp)
    return {(12,): "A1", (3, 9): "L1_2", (6, 6): "L1_0"}[tuple(counts)]


def surface_name(counts: dict[str, int]) -> str:
    """Canonical name as in the file: elements in alphabetical order with their counts."""
    return "".join(f"{e}{counts[e]}" for e in sorted(counts))


def surface_info(surface: str) -> dict:
    comp = parse_composition(surface)
    els = tuple(sorted(e for e, _ in comp))
    stype = structure_type(comp)
    major = max(comp, key=lambda x: x[1])[0] if stype == "L1_2" else ""
    return {"surface": surface, "stype": stype, "elements": "-".join(els), "pair": "-".join(els),
            "n_elements": len(els), "majority": major,
            "has_spin_metal": bool(set(els) & SPIN_METALS)}


def expected_surfaces(elements) -> pd.DataFrame:
    """All surfaces of the Mamun design for a set of metals: each pure metal (A1), and for each unordered pair
    AB (L1_0) plus A3B and AB3 (L1_2). 37 metals give 37 + 666 + 1,332 = 2,035 surfaces (Mamun 2019 p. 1)."""
    els = sorted(set(elements))
    names = [surface_name({e: 12}) for e in els]
    for a, b in combinations(els, 2):
        names += [surface_name({a: 6, b: 6}), surface_name({a: 9, b: 3}), surface_name({a: 3, b: 9})]
    return pd.DataFrame([surface_info(n) for n in names])


def _array(obj: dict) -> np.ndarray:
    shape, dtype, data = obj["__ndarray__"]
    return np.array(data, dtype=dtype).reshape(shape)


def read_atoms(atoms_json: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Atomic numbers, positions (Angstrom) and cell from one ASE database JSON string (first row)."""
    a = json.loads(atoms_json)["1"]
    return _array(a["numbers"]), _array(a["positions"]), _array(a["cell"]["array"])


def site_geometry(atoms_json: str, tol: float = COORD_TOL) -> dict:
    """Where the adsorbate sits on the relaxed slab. The binding atom is N when there is one, else H. Distances to
    metal atoms use the in-plane periodic images. coord = number of metal atoms within tol x the shortest
    distance (1 top, 2 bridge, 3 hollow, 4 four-fold); height = binding atom z minus the highest metal z
    (negative: below the top layer, subsurface)."""
    z, x, cell = read_atoms(atoms_json)
    metal = ~np.isin(z, (1, 7))
    ads = np.where(~metal)[0]
    if len(ads) == 0:
        raise ValueError("no adsorbate atom")
    n_idx = [i for i in ads if z[i] == 7]
    b = n_idx[0] if n_idx else ads[0]
    shifts = np.array([i * cell[0] + j * cell[1] for i, j in product((-1, 0, 1), repeat=2)])
    xm = x[metal]
    dist = np.linalg.norm(xm[:, None, :] + shifts[None, :, :] - x[b], axis=2).min(axis=1)
    dmin = float(dist.min())
    return {"n_metal": int(metal.sum()), "n_ads_atoms": int(len(ads)), "dmin": dmin,
            "coord": int((dist <= dmin * tol).sum()), "height": float(x[b, 2] - xm[:, 2].max())}


def site_table(raw: dict, adsorbates=ADSORBATES) -> pd.DataFrame:
    """One row per (surface, adsorbate, site) for single-adsorbate reactions of the given adsorbates."""
    rows = []
    for key, entry in raw.items():
        surface, _, prod = split_key(key)
        m = _PRODUCT.fullmatch(prod)
        if not m or m.group(1) not in adsorbates:
            continue
        ads = m.group(1)
        part = entry["raw"][ADS_KEY[ads]]
        rows.append({"surface": surface, "ads": ads, "site_n": int(m.group(2) or 0), "E": float(entry["ref_ads_eng"]),
                     "E_slab": float(entry["raw"]["star"]["energy_ref"]),
                     **site_geometry(part["atoms_json"])})
    t = pd.DataFrame(rows)
    info = pd.DataFrame([surface_info(s) for s in t.surface.unique()])
    return t.merge(info, on="surface", how="left").sort_values(["ads", "surface", "site_n"], ignore_index=True)


def best_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """One row per (adsorbate, surface): the lowest-energy site (the main target), with how many sites were
    available, the coordination and height of the best one, and whether a hollow (coord >= 3) was among them."""
    g = sites.groupby(["ads", "surface"])
    best = sites.loc[g.E.idxmin()].rename(columns={"E": "E_min", "coord": "best_coord", "height": "best_height",
                                                   "site_n": "best_site_n"})
    extra = g.agg(n_sites=("E", "size"), E_max=("E", "max"), has_hollow=("coord", lambda c: bool((c >= 3).any())))
    out = best.set_index(["ads", "surface"]).join(extra).reset_index()
    out["best_subsurface"] = out.best_height < 0
    cols = ["ads", "surface", "stype", "pair", "majority", "has_spin_metal", "E_min", "E_max", "n_sites",
            "best_site_n", "best_coord", "best_height", "best_subsurface", "has_hollow"]
    return out[cols].sort_values(["ads", "surface"], ignore_index=True)


def near_duplicate_sites(sites: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """Per (adsorbate, surface): number of consecutive gaps below tol eV between the sorted site energies (sites that
    relaxed to the same minimum; three such sites count 2)."""
    def count(e):
        e = np.sort(np.asarray(e))
        return int((np.diff(e) < tol).sum())
    return sites.groupby(["ads", "surface"]).E.apply(count).rename("near_dup_pairs").reset_index()


def coverage_by_element(best: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Share of the expected surfaces that contain each element and have a label, per adsorbate."""
    rows = []
    for el in sorted({e for p in expected.pair for e in p.split("-")}):
        exp_el = expected[expected.pair.str.split("-").map(lambda p: el in p)]
        row = {"element": el, "expected": len(exp_el)}
        for ads in sorted(best.ads.unique()):
            have = best[(best.ads == ads) & best.surface.isin(exp_el.surface)]
            row[f"n_{ads}"] = len(have)
            row[f"share_{ads}"] = len(have) / len(exp_el)
        rows.append(row)
    return pd.DataFrame(rows)


def infer_metal_subset(best: pd.DataFrame, ads: str = "NH", min_count: int = 3) -> list[str]:
    """Metals that appear in alloys (not only as a pure metal) for an adsorbate computed on a subset (Mamun 2019
    p. 2: hydrogenated species on 'alloys of 16 metals', which the paper does not name)."""
    sub = best[(best.ads == ads) & (best.stype != "A1")]
    counts = pd.Series([e for p in sub.pair for e in p.split("-")]).value_counts()
    return sorted(counts[counts >= min_count].index)


def table5_check(sites: pd.DataFrame) -> pd.DataFrame:
    """Mamun 2019 Table 5 values next to the sites of the same pure metal in the file."""
    rows = []
    for ads, vals in MAMUN_TABLE5.items():
        for el, v in vals.items():
            s = sites[(sites.ads == ads) & (sites.surface == f"{el}12")].sort_values("E")
            e = s.E.to_numpy()
            near = float(np.abs(e - v).min()) if len(e) else np.nan
            rows.append({"ads": ads, "metal": el, "table5_eV": v, "n_sites": len(e),
                         "lowest_eV": float(e[0]) if len(e) else np.nan,
                         "closest_site_diff_eV": near,
                         "closest_site_coord": int(s.coord.iloc[int(np.abs(e - v).argmin())]) if len(e) else -1,
                         "table5_is_lowest": bool(len(e) and abs(e[0] - v) < 0.005)})
    return pd.DataFrame(rows)
