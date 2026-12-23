"""Tests for hydrogen_ml.da3 (OC20 trajectories) and hydrogen_ml.da2 (OC22 metadata) on small synthetic files."""

import io
import lzma
import pickle
import tarfile

import numpy as np
import pytest

from hydrogen_ml import da2 as D2
from hydrogen_ml import da3 as D3

FRAME = """3
Lattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 20.0" Properties=species:S:1:pos:R:3:move_mask:L:1:tags:I:1:forces:R:3 energy={e} free_energy={e} pbc="T T T"
Pt 0.0 0.0 10.0 F 0 0.0 0.0 0.0
Pt 2.5 0.0 10.0 T 1 0.1 0.0 {f}
H 1.25 0.7 11.5 T 2 0.0 0.0 -0.02
"""


def _traj(energies, last_force=0.03):
    return "".join(FRAME.format(e=e, f=last_force if i == len(energies) - 1 else 0.5)
                   for i, e in enumerate(energies))


def test_parse_extxyz_frames():
    frames = D3.parse_extxyz(_traj([-10.0, -10.5, -10.6]))
    assert len(frames) == 3
    f = frames[-1]
    assert f["natoms"] == 3 and f["info"]["energy"] == pytest.approx(-10.6)
    assert f["info"]["pbc"] == "T T T"
    assert list(f["arrays"]["species"]) == ["Pt", "Pt", "H"]
    assert f["arrays"]["pos"].shape == (3, 3)
    assert f["arrays"]["tags"].tolist() == [0, 1, 2]
    assert f["arrays"]["move_mask"].tolist() == [False, True, True]


def test_trajectory_summary_uses_free_atoms():
    s = D3.trajectory_summary(D3.parse_extxyz(_traj([-10.0, -10.6], last_force=0.04)))
    assert s["n_frames"] == 2 and s["E_first"] == -10.0 and s["E_last"] == pytest.approx(-10.6)
    assert s["n_ads_atoms"] == 1 and s["n_surface_atoms"] == 1
    assert s["fmax_last"] == pytest.approx(np.hypot(0.1, 0.04))  # the fixed atom's force is ignored


def _tar(tmp_path, members, mode="w"):
    p = tmp_path / "1.tar"
    with tarfile.open(p, mode) as tf:
        for name, text in members.items():
            data = lzma.compress(text.encode())
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return p


def test_tar_members_and_read(tmp_path):
    p = _tar(tmp_path, {"1/1/random11.extxyz.xz": _traj([-1.0, -2.0]), "1/1/random12.extxyz.xz": _traj([-3.0]),
                        "notes.txt": "x"})
    m = D3.tar_members(p)
    assert set(m.sid.dropna()) == {"random11", "random12"} and m.ads_id.dropna().eq(1).all()
    with tarfile.open(p) as tf:
        assert D3.trajectory_summary(D3.read_member(tf, "1/1/random11.extxyz.xz"))["E_last"] == -2.0
        with pytest.raises(ValueError):
            D3.read_member(tf, "notes.txt")


def test_gzip_tar_streamed(tmp_path):
    # The real OC20 per-adsorbate ".tar" files are gzip-compressed and hold a system.txt of reference energies.
    p = tmp_path / "1.tar"
    with tarfile.open(p, "w:gz") as tf:
        for name, data in [("1/1/random11.extxyz.xz", lzma.compress(_traj([-1.0, -2.0]).encode())),
                           ("1/1/random12.extxyz.xz", lzma.compress(_traj([-3.0]).encode())),
                           ("1/system.txt", b"random11,-1.5\nrandom12,-2.25\n")]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    assert p.read_bytes()[:2] == b"\x1f\x8b"
    m = D3.tar_members(p)
    assert len(m) == 3 and set(m.sid.dropna()) == {"random11", "random12"}
    got, ref = D3.read_members(p, ["1/1/random12.extxyz.xz", "1/1/random11.extxyz.xz"], ads_id=1)
    assert D3.trajectory_summary(got["1/1/random11.extxyz.xz"])["E_last"] == -2.0
    assert D3.trajectory_summary(got["1/1/random12.extxyz.xz"])["n_frames"] == 1
    assert ref.to_dict() == {"random11": -1.5, "random12": -2.25}
    with pytest.raises(ValueError):
        D3.read_members(p, ["1/system.txt"])
    with pytest.raises(KeyError):
        D3.read_members(p, ["1/1/random99.extxyz.xz"])


def test_mapping_loaders(tmp_path):
    m20 = {"random11": {"bulk_id": 5, "ads_id": 1, "bulk_mpid": "mp-1", "bulk_symbols": "Pt4", "ads_symbols": "*H",
                        "miller_index": (1, 1, 1), "shift": np.float64(0.25), "top": True,
                        "adsorption_site": ((np.float64(1.0), np.float64(2.0), np.float64(3.0)),), "class": 0,
                        "anomaly": 0, "split": "train"}}
    p = tmp_path / "map.pkl"
    p.write_bytes(pickle.dumps(m20, protocol=4))
    df = D3.load_mapping(p)
    assert df.loc["random11", "ads_symbols"] == "*H" and df.index.name == "sid"
    m22 = {7: {"bulk_id": "mp-2", "miller_index": (1, 0, 0), "nads": 1, "traj_id": "x", "bulk_symbols": "Ti2O4",
               "slab_sid": 6, "ads_symbols": "H"}, 6: {"bulk_id": "mp-2", "miller_index": (1, 0, 0), "nads": 0,
               "traj_id": "y", "bulk_symbols": "Ti2O4", "slab_sid": None, "ads_symbols": None}}
    p2 = tmp_path / "meta.pkl"
    p2.write_bytes(pickle.dumps(m22, protocol=4))
    d2 = D2.load_metadata(p2)
    assert d2.loc[6, "ads_symbols"] == "" and d2.loc[7, "nads"] == 1


def test_lmdb_files_lists_archive_headers(tmp_path):
    path = tmp_path / "lmdbs.tar.gz"
    with tarfile.open(path, "w:gz") as tf:
        for name, data in [("x/data/oc22/is2re-total/train/data.0000.lmdb", b"a" * 10),
                           ("x/data/oc22/is2re-total/train/data.0000.lmdb-lock", b"b" * 3),
                           ("x/data/oc22/is2re-total/val_id/data.0000.lmdb", b"c" * 7),
                           ("x/README.md", b"r")]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    L = D2.lmdb_files(path)
    assert sorted(L.split) == ["train", "val_id"]
    assert L.set_index("split").bytes.to_dict() == {"train": 10, "val_id": 7}


def test_anomaly_names_follow_the_oc20_documentation():
    assert D3.ANOMALY_NAMES[1] == "adsorbate dissociated" and D3.ANOMALY_NAMES[2] == "adsorbate desorbed"
