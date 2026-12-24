"""DB5 on small synthetic data: file names, reader, inputs, the three splits and what they show."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db5 as D

N, SAMPLES = 20, 401
GAIN = {("normal", 1): 1.0, ("starvation", 1): 1.6, ("drying", 1): 2.4,
        ("normal", 2): 2.4, ("starvation", 2): 3.2, ("drying", 2): 4.0}  # cell 2 answers more strongly in every state


def _responses(state, mea, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, SAMPLES)
    wave = np.sin(2 * np.pi * 3 * t) * 5e-3 * GAIN[(state, mea)]
    return 0.7 + wave + rng.normal(0, 2e-4, (N, SAMPLES))


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    p = tmp_path_factory.mktemp("db5") / "AC Voltage Responses.zip"
    with zipfile.ZipFile(p, "w") as z:
        for k, state in enumerate(D.STATES):
            for mea in (1, 2):
                v = np.column_stack([_responses(state, mea, 10 * k + mea), np.full(N, k)])
                text = "\n".join(",".join(f"{x:.6f}" for x in row) for row in v)
                z.writestr(f"Data/{'New_MEA_' if mea == 2 else ''}{state.capitalize()}_Voltage_Response.csv", text)
        z.writestr("Data/README.md", "x")
        z.writestr("__MACOSX/Data/._Normal_Voltage_Response.csv", "x")
    return p


@pytest.fixture(scope="module")
def data(archive):
    return D.read_responses(archive)


@pytest.mark.parametrize("name, want", [
    ("a/Drying_Voltage_Response.csv", (1, "drying")), ("New_MEA_Normal_Voltage_Response.csv", (2, "normal")),
    ("MEA 2 starvation.csv", (2, "starvation")), ("MEA_1_starvation.csv", (1, "starvation")),
    ("README.md", None), ("polarisation.csv", None), ("._Normal_Voltage_Response.csv", None)])
def test_label_file(name, want):
    assert D.label_file(name) == want


def test_list_files_finds_the_six(archive):
    f = D.list_files(archive)
    assert list(zip(f["mea"], f["state"])) == [(m, s) for m in (1, 2) for s in D.STATES]


def test_reader_splits_off_the_label_and_averages_blocks(data):
    X, T = data
    assert X.shape == (6 * N, SAMPLES // D.BLOCK)
    assert (T["samples"] == SAMPLES).all()
    assert T.groupby("state")["label"].nunique().eq(1).all()
    assert T.groupby(["mea", "state"])["order"].max().eq(N - 1).all()


def test_block_mean_drops_the_remainder():
    assert D.block_mean(np.arange(7.0), 3).tolist() == [1.0, 4.0]


def test_inputs(data):
    X, _ = data
    assert np.allclose(D.inputs(X, "from start")[:, 0], 0)
    z = D.inputs(X, "shape")
    assert np.allclose(z.mean(axis=1), 0, atol=1e-4) and np.allclose(z.std(axis=1), 1, atol=1e-4)
    assert np.allclose(D.inputs(X * 2 + 0.1, "shape"), z, atol=1e-3)
    with pytest.raises(ValueError):
        D.inputs(X, "other")


def test_splits_do_not_overlap_and_stay_in_their_cell(data):
    _, T = data
    for tr, te in (D.random_split(T, 1, 0), D.time_split(T, 1)):
        assert not set(tr) & set(te)
        assert set(T.loc[np.r_[tr, te], "mea"]) == {1} and len(tr) + len(te) == 3 * N
        assert T.loc[te, "state"].value_counts().tolist() == [N // 5] * 3
    _, te = D.time_split(T, 1)
    assert T.loc[te, "order"].min() == N - N // 5
    tr, te = D.other_cell(T, 1)
    assert set(T.loc[tr, "mea"]) == {1} and set(T.loc[te, "mea"]) == {2}
    tr, te = D.other_cell(T, 1, 3)
    assert not set(tr) & set(te) and (T.loc[tr, "mea"] == 2).sum() == 9 and T.loc[te, "order"].min() == 3


def test_a_random_split_hides_what_the_other_cell_shows(data):
    X, T = data
    r = D.split_table(X, T, kinds=("from start",), seeds=(0,))
    r = r[(r["model"] == "random forest") & (r["train_mea"] == 1)].set_index("split")["accuracy"]
    assert r["random 20 %, same cell"] == 1.0
    assert r["other cell"] < 0.9


def test_accuracy_and_recalls_agree(data):
    X, T = data
    tr, te = D.other_cell(T, 1)
    e = D.evaluate(D.inputs(X, "from start"), T, tr, te, D.models()["linear SVM"])
    assert e["accuracy"] == pytest.approx(np.mean([e[f"recall_{s}"] for s in D.STATES]))


def test_labels_of_the_new_cell_help(data):
    X, T = data
    r = D.new_cell_labels(X, T, n_new=(0, 5), kinds=("from start",))
    g = r.groupby("n_new_per_state")["accuracy"].mean()
    assert g[5] > g[0]


def test_neighbour_check_sees_drift():
    n, m = 60, 40
    X = np.cumsum(np.full((n, m), 1e-4), axis=0).astype(np.float32) * np.linspace(0, 1, m, dtype=np.float32)
    T = pd.DataFrame({"mea": 1, "state": "normal", "order": np.arange(n), "mean_V": X.mean(axis=1)})
    r = D.neighbour_check(X, T).iloc[0]
    assert r["next_rms_mV"] < 0.2 * r["random_rms_mV"]
    assert r["drift_first_to_last_mV"] > 0


def test_raw_headers_read_the_instrument_and_the_date(tmp_path):
    p = tmp_path / "raw.zip"
    head = "EXPLAIN\r\nTAG\tX\r\nDATE\tLABEL\t9/2/2024\tDate\r\nTIME\tLABEL\t15:04:05\tTime\r\nPSTAT\tPSTAT\tREF-1\tPotentiostat\r\n"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("Raw/Normal/a_#1.DTA", head + "1\t2\t3\r\n" * 200)
        z.writestr("Raw/Normal/._a_#1.DTA", "x")
        z.writestr("Raw/readme.txt", "x")
    h = D.raw_headers(p)
    assert len(h) == 1
    assert h.iloc[0].tolist() == ["Raw/Normal", "a_#1.DTA", "REF-1", "9/2/2024", "15:04:05"]
