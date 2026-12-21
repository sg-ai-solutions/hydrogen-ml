"""Tests for hydrogen_ml.da3_labels (OC20 *H, *N, *NH labels) on small synthetic gzip tars and a fake mapping."""

import io
import lzma
import pickle
import tarfile

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import da3_labels as L

HEAD = ('Lattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 20.0" '
        'Properties=species:S:1:pos:R:3:move_mask:L:1:tags:I:1:forces:R:3 energy={e} free_energy={e} pbc="T T T"')


def _frame(e, f_last, dz=0.0, nh=False, h_z=11.5):
    atoms = [("Pt", 0.0, 0.0, 10.0, "F", 0, 0.0, 0.0, 0.9),   # fixed: its force is ignored
             ("Pt", 2.5, 0.0, 10.0 + dz, "T", 1, 0.0, 0.0, f_last),
             ("N" if nh else "H", 4.75, 0.0, h_z, "T", 2, 0.0, 0.0, 0.0)]  # 0.25 A from x = 0 across the cell edge
    if nh:
        atoms.append(("H", 4.75, 0.0, h_z + 1.02, "T", 2, 0.0, 0.0, 0.0))
    lines = [str(len(atoms)), HEAD.format(e=e)]
    lines += [f"{s} {x} {y} {z} {m} {t} {fx} {fy} {fz}" for s, x, y, z, m, t, fx, fy, fz in atoms]
    return "\n".join(lines) + "\n"


def _traj(energies, f_last=0.03, **kw):
    n = len(energies)
    return "".join(_frame(e, f_last if i == n - 1 else 0.5, dz=0.2 * i / max(n - 1, 1), **kw)
                   for i, e in enumerate(energies))


def _tar(path, members, system_txt=None, ads_id=1):
    with tarfile.open(path, "w:gz") as tf:
        items = [(f"{ads_id}/{ads_id}/{sid}.extxyz.xz", lzma.compress(text.encode())) for sid, text in members.items()]
        items.append(("README.txt", b"not a trajectory"))
        if system_txt is not None:
            items.append((f"{ads_id}/system.txt", system_txt.encode()))
        d = tarfile.TarInfo(f"{ads_id}/")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
        for name, data in items:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return path


def _mapping():
    def row(ads_id, bulk_id, symbols, miller=(1, 1, 1), shift=0.25, top=True, anomaly=0, split="train", cls=0):
        return {"bulk_id": bulk_id, "ads_id": ads_id, "bulk_mpid": f"mp-{bulk_id}", "bulk_symbols": symbols,
                "ads_symbols": {1: "*H", 74: "*NH", 77: "*N"}.get(ads_id, "*CO"), "miller_index": miller,
                "shift": np.float64(shift), "top": np.bool_(top),
                "adsorption_site": ((np.float64(1.0), np.float64(2.0), np.float64(12.0)),), "class": cls,
                "anomaly": anomaly, "split": split}
    return {"random1": row(1, 10, "Pt4Ru4"),                       # two sites on one slab
            "random2": row(1, 10, "Pt4Ru4"),
            "random3": row(1, 11, "Te4Pb4", anomaly=3, cls=2),      # surface changed
            "random4": row(1, 12, "Pt2", split="val_oos_bulk"),     # not converged in the tar
            "random5": row(1, 13, "TiGeRu2", split="val_is"),       # no reference energy
            "random6": row(1, 14, "CuZn", split="test_is"),         # test: never in the tars
            "random7": row(77, 10, "Pt4Ru4"),                       # another adsorbate
            "random9": row(5, 10, "Pt4Ru4")}                        # not one of the three adsorbates


def _labels(tmp_path):
    tar = _tar(tmp_path / "1.tar",
               {"random1": _traj([-10.0, -10.4, -10.5]), "random2": _traj([-10.0, -10.8]),
                "random3": _traj([-20.0, -25.0]), "random4": _traj([-30.0, -30.2], f_last=0.08),
                "random5": _traj([-5.0]), "random8": _traj([-1.0])},
               system_txt="random1,-10.1\nrandom2,-10.2\nrandom3,-20.0\nrandom4,-30.0\nrandom8,-1.0\n")
    got = L.extract_tar(tar, 1)
    traj = L.attach_reference(got["trajectories"], got["ref"])
    systems = L.systems_table(pd.DataFrame.from_dict(_mapping(), orient="index").rename_axis("sid"),
                              {"random1": "slab1", "random2": "slab1"})
    lab, orphans = L.label_table(systems, traj)
    return got, traj, lab, orphans


def test_extract_and_reference(tmp_path):
    got, traj, _, _ = _labels(tmp_path)
    assert got["ref"].to_dict()["random1"] == -10.1
    assert got["skipped"].member.tolist() == ["README.txt"]
    t = traj.set_index("sid")
    assert t.loc["random1", "n_frames"] == 3 and t.loc["random1", "E_first"] == -10.0
    assert t.loc["random1", "E_ads"] == pytest.approx(-10.5 - (-10.1))           # E_last - E_ref
    assert t.loc["random1", "E_ads_first"] == pytest.approx(0.1)
    assert t.loc["random1", "fmax_last"] == pytest.approx(0.03)                  # fixed atom ignored
    assert np.isnan(t.loc["random5", "E_ref"]) and np.isnan(t.loc["random5", "E_ads"])  # no line in system.txt
    # geometry: H at x = 4.75 is 0.25 A from the Pt at x = 0 through the periodic edge, 1.5 A up
    assert t.loc["random1", "ads_slab_dmin"] == pytest.approx(np.hypot(0.25, 1.5))
    assert t.loc["random1", "slab_disp_max"] == pytest.approx(0.2)
    assert t.loc["random1", "ads_height"] == pytest.approx(1.3)


def test_parallel_pass_matches_serial(tmp_path):
    tar = _tar(tmp_path / "1.tar", {f"random{i}": _traj([-1.0 * i, -1.0 * i - 0.5]) for i in range(1, 9)},
               system_txt="".join(f"random{i},{-1.0 * i}\n" for i in range(1, 9)))
    a = L.extract_tar(tar, 1)["trajectories"]
    b = L.extract_tar(tar, 1, workers=2)["trajectories"]
    pd.testing.assert_frame_equal(a, b)


def test_broken_member_is_recorded(tmp_path):
    p = tmp_path / "1.tar"
    with tarfile.open(p, "w:gz") as tf:
        for name, data in [("1/1/random1.extxyz.xz", b"not xz"),
                           ("1/1/random2.extxyz.xz", lzma.compress(b"3\nenergy=1\nPt 0 0 0\n"))]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    got = L.extract_tar(p, 1)
    t = got["trajectories"].set_index("sid")
    assert got["ref"] is None
    assert t.loc["random1", "error"].startswith("LZMAError") and np.isnan(t.loc["random1", "n_frames"])
    assert "truncated" in t.loc["random2", "error"]


def test_nh_bond():
    s = L.scan_trajectory(_traj([-3.0, -3.5], nh=True))
    assert s["n_ads_atoms"] == 2 and s["d_NH"] == pytest.approx(1.02)


def test_flags_and_counts(tmp_path):
    _, _, lab, orphans = _labels(tmp_path)
    assert set(lab.index) == {f"random{i}" for i in (1, 2, 3, 4, 5, 6, 7)}
    assert orphans.sid.tolist() == ["random8"] and orphans.reason.tolist() == ["not in mapping"]
    assert lab.loc["random6", "in_tar"] == False and lab.loc["random5", "has_ref"] == False
    assert lab.loc["random4", "converged"] == False and lab.loc["random3", "anomaly_ok"] == False
    assert lab.loc["random3", "extreme"] and not lab.loc["random3", "implausible"]   # E_ads = -5 eV, z = -30
    assert lab.usable[lab.usable].index.tolist() == ["random1", "random2"]
    fc = L.filter_counts(lab).set_index("ads")
    assert fc.loc["*H"].tolist()[:5] == [6, 5, 5, 5, 4]                          # mapping, train/val, tar, read, ref
    assert fc.loc["*H", "converged (fmax <= 0.05)"] == 3 and fc.loc["*H", "anomaly 0"] == 2
    assert fc.loc["*N", "mapping"] == 1 and fc.loc["*N", "in a tar"] == 0


def test_extreme_and_implausible():
    df = pd.DataFrame({"ads": "*H", "E_ads": [0.0, 0.1, -0.1, 0.2, -0.2, 3.0, -12.0], "E_ref": -1.0,
                       "n_frames": 2.0, "error": None, "fmax_last": 0.01, "anomaly": 0,
                       "ads_slab_dmin": 1.6, "d_NH": np.nan, "slab_disp_max": 0.1},
                      index=[f"s{i}" for i in range(7)])
    f = L.add_flags(df)
    assert f.z["s0"] == pytest.approx(0.0)
    assert f.extreme.tolist() == [False] * 5 + [True, True]
    assert f.implausible.tolist() == [False] * 6 + [True]
    assert f.usable.sum() == 5


def test_grouping_keys(tmp_path):
    assert L.composition_keys("Te4Pb4") == {"composition": "PbTe", "elements": "Pb-Te", "n_elements": 2}
    assert L.composition_keys("TiGeRu2")["composition"] == "GeRu2Ti"
    assert L.composition_keys("Pt2") == {"composition": "Pt", "elements": "Pt", "n_elements": 1}
    with pytest.raises(ValueError):
        L.composition_keys("pt2")
    _, _, lab, _ = _labels(tmp_path)
    assert lab.loc["random1", "element_pair"] == "Pt-Ru" and lab.loc["random4", "element_pair"] == "Pt"
    assert pd.isna(lab.loc["random5", "element_pair"])                           # ternary
    assert lab.loc["random1", "surface_key"] == "10|(1,1,1)|0.2500|T"
    assert lab.loc["random1", "slab_sid"] == "slab1" and lab.loc["random3", "slab_sid"] is None
    assert lab.loc["random1", "n_sites_slab"] == 2 and lab.loc["random2", "repeat_dup"]
    assert not lab.loc["random7", "slab_repeat"]                                 # other adsorbate, own count
    assert lab.loc["random4", "miller"] == "(1,1,1)" and lab.loc["random1", "site_z"] == 12.0


def test_lowest_sites(tmp_path):
    _, _, lab, _ = _labels(tmp_path)
    best = L.lowest_sites(lab).set_index(["ads", "surface_key"])
    b = best.loc[("*H", "10|(1,1,1)|0.2500|T")]
    assert b.n_sites == 2 and b.n_usable == 2 and b.sid_min == "random2"
    assert b.E_min == pytest.approx(-10.8 + 10.2) and not b.lowest_flagged and not b.label_changed
    c = best.loc[("*H", "11|(1,1,1)|0.2500|T")]                                 # only a flagged site
    assert c.lowest_flagged and pd.isna(c.E_min) and c.E_min_all == pytest.approx(-5.0)
    # dropping a flagged lower site changes the label
    lab2 = lab.copy()
    lab2.loc["random2", "usable"] = False
    b2 = L.lowest_sites(lab2).set_index(["ads", "surface_key"]).loc[("*H", "10|(1,1,1)|0.2500|T")]
    assert b2.lowest_flagged and b2.label_changed and b2.label_shift == pytest.approx(0.2)


def test_inputs_read_only_through_safe_pickle(tmp_path, monkeypatch):
    p, s = tmp_path / "map.pkl", tmp_path / "slab.pkl"
    p.write_bytes(pickle.dumps(_mapping(), protocol=4))
    s.write_bytes(pickle.dumps({"random1": "slab1", "random9": "slab9", "other": "x"}, protocol=4))

    def _forbidden(*a, **k):
        raise AssertionError("plain pickle used")

    monkeypatch.setattr(pickle, "load", _forbidden)
    monkeypatch.setattr(pickle, "loads", _forbidden)
    monkeypatch.setattr(pd, "read_pickle", _forbidden)
    m, slab = L.load_inputs(p, s)
    assert sorted(m.index) == [f"random{i}" for i in range(1, 8)]                # *H and *N only, random9 dropped
    assert slab == {"random1": "slab1"}
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(b"cos\ngetcwd\n(tR.")                                         # a pickle that calls os.getcwd
    with pytest.raises(pickle.UnpicklingError):
        L.load_inputs(bad)
