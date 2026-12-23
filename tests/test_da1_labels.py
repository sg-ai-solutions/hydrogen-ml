"""Tests for hydrogen_ml.da1_labels on small synthetic slabs shaped like the CatBench Mamun file."""

import json

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import da1 as D1
from hydrogen_ml import da1_labels as L

A = 2.8
CELL60 = np.array([[2 * A, 0.0, 0.0], [A, A * np.sqrt(3), 0.0], [0.0, 0.0, 25.0]])
CELL120 = np.array([[2 * A, 0.0, 0.0], [-A, A * np.sqrt(3), 0.0], [0.0, 0.0, 25.0]])  # same lattice, other setting


def _nd(a, dtype):
    a = np.asarray(a, dtype=dtype)
    return {"__ndarray__": [list(a.shape), dtype, a.ravel().tolist()]}


def _json(numbers, positions, cell):
    row = {"cell": {"array": _nd(cell, "float64"), "__ase_objtype__": "cell"}, "numbers": _nd(numbers, "int64"),
           "pbc": _nd([True, True, True], "bool"), "positions": _nd(positions, "float64"), "unique_id": "x"}
    return json.dumps({"1": row, "ids": [1], "nextid": 2})


def _slab():
    """A 3-layer 2 x 2 L1_2-like slab: one Pt (78) and three Ru (44) per layer, ABC stacking."""
    num, pos = [], []
    for layer, z in enumerate((10.0, 12.2, 14.4)):
        off = layer * np.array([A / 2, A * np.sqrt(3) / 6])
        for k, (i, j) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            xy = np.array([i * A + j * A / 2, j * A * np.sqrt(3) / 2]) + off
            pos.append([xy[0], xy[1], z])
            num.append(78 if k == 0 else 44)
    return np.array(num), np.array(pos)


def _transform(num, pos, theta_deg, mirror, shift, perm_seed=0):
    r = L._rotation(np.deg2rad(theta_deg), mirror)
    p = pos @ r.T + np.asarray(shift)
    order = np.random.default_rng(perm_seed).permutation(len(num))
    return num[order], p[order]


HOLLOW = [A / 2, A * np.sqrt(3) / 6 + A * np.sqrt(3) / 3, 15.4]


def test_equivalent_settings_give_zero_displacement():
    num, pos = _slab()
    adslab = _json(list(num) + [7], list(pos) + [HOLLOW], CELL60)
    for theta, mirror in ((120, False), (60, True), (0, True)):
        sn, sp = _transform(num, pos, theta, mirror, [1.3, -0.7, 0.0])
        star = _json(sn, sp, CELL120)
        dmax, dmean = L.substrate_displacement(star, adslab)
        assert dmax < 1e-6 and dmean < 1e-6
        # the plain same-index comparison would report a large displacement
        assert np.linalg.norm(sp - pos, axis=1).max() > 1.0


def test_moved_atom_is_found():
    num, pos = _slab()
    moved = pos.copy()
    moved[8, 2] += 0.8  # one top-layer Pt pulled up by 0.8 Angstrom
    sn, sp = _transform(num, pos, 240, False, [0.4, 0.4, 0.0], perm_seed=3)
    dmax, _ = L.substrate_displacement(_json(sn, sp, CELL120), _json(list(num) + [1], list(moved) + [HOLLOW], CELL60))
    assert dmax == pytest.approx(0.8, abs=1e-6)


def test_composition_mismatch_is_infinite():
    num, pos = _slab()
    other = num.copy()
    other[1] = 78
    assert L.substrate_displacement(_json(other, pos, CELL60), _json(num, pos, CELL60))[0] == np.inf


def test_nh_bond():
    num, pos = _slab()
    j = _json(list(num) + [7, 1], list(pos) + [HOLLOW, [HOLLOW[0], HOLLOW[1], HOLLOW[2] + 1.03]], CELL60)
    assert L.nh_bond(j) == pytest.approx(1.03)
    assert np.isnan(L.nh_bond(_json(list(num) + [7], list(pos) + [HOLLOW], CELL60)))


def _entry(star_pos, ads_pos, ads_numbers, e_ads):
    num, _ = _slab()
    star = {"stoi": -1, "energy_ref": -100.0, "atoms_json": _json(num, star_pos, CELL60)}
    key = {(1,): "Hstar", (7,): "Nstar"}[tuple(ads_numbers)]
    raw = {"star": star, key: {"stoi": 1, "energy_ref": e_ads,
                               "atoms_json": _json(list(num) + list(ads_numbers), list(ads_pos), CELL60)},
           "H2gas": {"stoi": -0.5, "energy_ref": -30.0, "atoms_json": "{}"}}
    return {"raw": raw, "ref_ads_eng": float(sum(p["stoi"] * p["energy_ref"] for p in raw.values())),
            "adsorbate_indices": [[12]]}


def test_flags_and_lowest_kept():
    num, pos = _slab()
    moved = pos.copy()
    moved[8, 2] += 0.9
    raw = {
        "Pt3Ru9_0.5H2(g) + * -> H*": _entry(pos, list(moved) + [HOLLOW], [1], e_ads=-116.0),  # lowest, moved
        "Pt3Ru9_0.5H2(g) + * -> H*_1": _entry(pos, list(pos) + [HOLLOW], [1], e_ads=-115.6),
    }
    sites = D1.site_table(raw)
    chk = L.geometry_checks(raw, sites)
    assert chk.moved.tolist() == [True, False] and not chk.desorbed.any() and not chk.split.any()
    best = L.lowest_with_flags(sites, chk)
    row = best.iloc[0]
    assert row.E_min == pytest.approx(-1.0) and bool(row.flagged)
    assert row.E_min_kept == pytest.approx(-0.6) and row["shift"] == pytest.approx(0.4)
    summ = L.flag_summary(chk, best).iloc[0]
    assert summ.moved == 1 and summ.lowest_flagged == 1 and summ.labels_changed == 1


def test_n_reference_recovers_offset_and_peak():
    c = 5.3
    best = pd.DataFrame({"ads": "N", "surface": [f"{m}12" for m in ("Pt", "Ru", "Co", "Mo")], "stype": "A1"})
    best["E_min"] = c - best.surface.str[:-2].map(L.HANSGEN_QN0) * L.KCAL_TO_EV
    ref = L.n_reference(best)
    assert ref["n_metals"] == 4 and ref["offset"] == pytest.approx(c) and ref["offset_sd"] == pytest.approx(0, abs=1e-9)
    assert ref["free_slope"] == pytest.approx(-1.0)
    assert ref["peak_da1"] == pytest.approx(c - 134 * L.KCAL_TO_EV)
    assert "Ni" in ref["missing"]


def test_window_counts():
    best = pd.DataFrame({"ads": "N", "surface": ["Co6Fe6", "Pt6Ru6", "Cu12", "Mo12"], "stype": ["L1_0", "L1_0", "A1", "A1"],
                         "E_min": [-0.5, -0.2, 1.5, -2.0]})
    w = L.window_counts(best, peak=-0.5)
    assert w["in_window"] == 2 and w["in_window_no_precious"] == 1 and w["surfaces"] == 4


def test_error_by_label_group():
    flags = pd.DataFrame({"ads": "N", "surface": list("abcd"), "flagged": [True, False, False, True],
                          "E_min_kept": [0.1, 0.2, 0.3, np.nan], "has_hollow": [True, False, True, True]})
    m = L.label_group_masks(flags, ["c", "b", "a"], "N")
    assert m["label replaced"].tolist() == [False, False, True] and m["no hollow site"].tolist() == [False, True, False]
    assert m["clean label"].tolist() == [True, False, False]
    pred = pd.DataFrame({"surface": ["c", "b", "a"], "y": [0.0, 0.0, 0.0], "yhat": [0.1, -1.5, 2.5]})
    e = L.error_by_label_group(pred, flags, "N").set_index("group")
    assert e.loc["all", "n"] == 3 and e.loc["clean label", "MAE"] == pytest.approx(0.1)
    assert e.loc["all", "n_over_1eV"] == 2 and e.loc["label replaced", "max_error"] == pytest.approx(2.5)
