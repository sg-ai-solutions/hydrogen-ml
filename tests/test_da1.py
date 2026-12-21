"""Tests for hydrogen_ml.da1 on small synthetic entries shaped like the CatBench Mamun file."""

import json

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import da1 as D1

A = 2.8  # in-plane spacing of the synthetic top layer (Angstrom)
CELL = [[2 * A, 0.0, 0.0], [A, A * np.sqrt(3), 0.0], [0.0, 0.0, 25.0]]


def _nd(a, dtype):
    a = np.asarray(a, dtype=dtype)
    return {"__ndarray__": [list(a.shape), dtype, a.ravel().tolist()]}


def _atoms_json(numbers, positions):
    row = {"cell": {"array": _nd(CELL, "float64"), "__ase_objtype__": "cell"}, "numbers": _nd(numbers, "int64"),
           "pbc": _nd([True, True, True], "bool"), "positions": _nd(positions, "float64"), "unique_id": "x"}
    return json.dumps({"1": row, "ids": [1], "nextid": 2})


def _slab(els):
    """12 metal atoms: three 2 x 2 layers on a triangular lattice, top layer at z = 14."""
    pos, num = [], []
    for layer, z in enumerate((10.0, 12.0, 14.0)):
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
            pos.append([i * A + j * A / 2, j * A * np.sqrt(3) / 2, z])
            num.append(els[(layer * 4 + i + 2 * j) % len(els)])
    return num, pos


def _entry(els, ads_xyz, ads_numbers, e_slab=-100.0, e_ads=-101.0, gas=(("H2gas", -0.5, -30.0),)):
    num, pos = _slab(els)
    for z_, xyz in zip(ads_numbers, ads_xyz):
        num.append(z_)
        pos.append(xyz)
    star = {"stoi": -1, "energy_ref": e_slab, "atoms_json": _atoms_json(*_slab(els))}
    key = {(1,): "Hstar", (7,): "Nstar", (1, 7): "NHstar"}[tuple(sorted(ads_numbers))]
    raw = {"star": star, key: {"stoi": 1, "energy_ref": e_ads, "atoms_json": _atoms_json(num, pos)}}
    for name, stoi, e in gas:
        raw[name] = {"stoi": stoi, "energy_ref": e, "atoms_json": "{}"}
    return {"raw": raw, "ref_ads_eng": float(sum(p["stoi"] * p["energy_ref"] for p in raw.values())),
            "adsorbate_indices": [[12]]}


TOP = [0.0, 0.0, 15.6]
BRIDGE = [A / 2, 0.0, 15.2]
HOLLOW = [A / 2, A * np.sqrt(3) / 6, 15.0]
SUB = [A / 2, A * np.sqrt(3) / 6, 13.0]


def test_split_key_and_energy():
    e = _entry([78], [HOLLOW], [1], e_slab=-100.0, e_ads=-115.4, gas=(("H2gas", -0.5, -30.0),))
    assert D1.split_key("Pt9Ti3_0.5H2(g) + * -> H*_1") == ("Pt9Ti3", "0.5H2(g) + * -> H*_1", "H*_1")
    assert D1.reaction_energy(e) == pytest.approx(-0.4)
    assert e["ref_ads_eng"] == pytest.approx(-0.4)


def test_parse_composition_and_types():
    assert D1.parse_composition("Pt9Ti3") == [("Pt", 9), ("Ti", 3)]
    assert D1.structure_type(D1.parse_composition("Au3Pt9")) == "L1_2"
    assert D1.structure_type(D1.parse_composition("Al6Y6")) == "L1_0"
    assert D1.structure_type(D1.parse_composition("Pt12")) == "A1"
    with pytest.raises(ValueError):
        D1.parse_composition("Pt9Ti2")
    info = D1.surface_info("Au3Pt9")
    assert info["pair"] == "Au-Pt" and info["majority"] == "Pt"
    assert D1.surface_info("Fe6Pt6")["has_spin_metal"]


def test_expected_surfaces_counts():
    els =["Ag", "Au", "Cu", "Pt"]
    exp = D1.expected_surfaces(els)
    assert len(exp) == 4 + 3 * 6
    assert exp.stype.value_counts().to_dict() == {"L1_2": 12, "L1_0": 6, "A1": 4}
    assert {"Au3Pt9", "Au9Pt3", "Au6Pt6", "Pt12"} <= set(exp.surface)


@pytest.mark.parametrize("xyz,coord", [(TOP, 1), (BRIDGE, 2), (HOLLOW, 3)])
def test_site_geometry_coordination(xyz, coord):
    num, pos = _slab([78])
    g = D1.site_geometry(_atoms_json(num + [1], pos + [xyz]))
    assert g["coord"] == coord
    assert g["n_metal"] == 12 and g["height"] > 0


def test_site_geometry_subsurface_and_nh_binding_atom():
    num, pos = _slab([78])
    assert D1.site_geometry(_atoms_json(num + [7], pos + [SUB]))["height"] < 0
    # NH: N in the hollow, H straight above it; the binding atom is N
    g = D1.site_geometry(_atoms_json(num + [7, 1], pos + [HOLLOW, [HOLLOW[0], HOLLOW[1], 16.0]]))
    assert g["coord"] == 3 and g["n_ads_atoms"] == 2


def _raw():
    return {
        "Pt12_0.5H2(g) + * -> H*": _entry([78], [TOP], [1], e_ads=-115.2),
        "Pt12_0.5H2(g) + * -> H*_1": _entry([78], [HOLLOW], [1], e_ads=-115.5),
        "Pt12_0.5H2(g) + * -> H*_2": _entry([78], [BRIDGE], [1], e_ads=-115.495),
        "Pt12_H2(g) + 2* -> 2H*": _entry([78], [HOLLOW], [1], e_ads=-131.0, gas=(("H2gas", -1.0, -30.0),)),
        "Au3Pt9_0.5N2(g) + * -> N*": _entry([78, 79], [SUB], [7], e_ads=-108.0, gas=(("N2gas", -0.5, -16.0),)),
        "Au3Pt9_0.5N2(g) + * -> N*_1": _entry([78, 79], [TOP], [7], e_ads=-107.0, gas=(("N2gas", -0.5, -16.0),)),
    }


def test_reaction_and_site_tables():
    raw = _raw()
    r = D1.reaction_table(raw)
    assert len(r) == 6 and np.allclose(r.E, r.E_recomputed)
    s = D1.site_table(raw)
    assert len(s) == 5  # 2H* is left out
    assert set(s.ads) == {"H", "N"}
    assert s[s.surface == "Pt12"].site_n.tolist() == [0, 1, 2]


def test_best_sites_and_duplicates():
    s = D1.site_table(_raw())
    b = D1.best_sites(s).set_index(["ads", "surface"])
    assert b.loc[("H", "Pt12"), "E_min"] == pytest.approx(-0.5)
    assert b.loc[("H", "Pt12"), "best_coord"] == 3 and b.loc[("H", "Pt12"), "n_sites"] == 3
    assert bool(b.loc[("N", "Au3Pt9"), "best_subsurface"])
    nd = D1.near_duplicate_sites(s).set_index(["ads", "surface"]).near_dup_pairs
    assert nd[("H", "Pt12")] == 1 and nd[("N", "Au3Pt9")] == 0


def test_coverage_and_subset():
    best = pd.DataFrame({"ads": ["NH"] * 4 + ["H"], "surface": ["Ag6Au6", "Ag9Au3", "Au6Cu6", "Pt12", "Pt12"],
                         "stype": ["L1_0", "L1_2", "L1_0", "A1", "A1"],
                         "pair": ["Ag-Au", "Ag-Au", "Au-Cu", "Pt", "Pt"]})
    assert D1.infer_metal_subset(best, "NH", min_count=1) == ["Ag", "Au", "Cu"]
    exp = D1.expected_surfaces(["Ag", "Au", "Cu", "Pt"])
    cov = D1.coverage_by_element(best, exp).set_index("element")
    assert cov.loc["Pt", "expected"] == 1 + 3 * 3
    assert cov.loc["Pt", "n_H"] == 1 and cov.loc["Au", "n_NH"] == 3


def test_table5_check_on_synthetic_pure_metal():
    s = pd.DataFrame({"ads": ["H", "H"], "surface": ["Pt12", "Pt12"], "E": [-0.312, -0.2], "coord": [1, 3]})
    t = D1.table5_check(s)
    row = t[(t.ads == "H") & (t.metal == "Pt")].iloc[0]
    assert row.table5_is_lowest and row.closest_site_coord == 1
    assert t[(t.ads == "N")].n_sites.eq(0).all()
