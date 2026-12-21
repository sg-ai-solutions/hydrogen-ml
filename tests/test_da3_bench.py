"""Tests for hydrogen_ml.da3_bench (OC20 benchmark) on small synthetic slab tables. No OC20 file needed."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from hydrogen_ml import da1_bench as B  # noqa: E402
from hydrogen_ml import da3_bench as D  # noqa: E402
from hydrogen_ml import figures_catalysts_bench as FA  # noqa: E402

BULKS = [("Pt", "Pt"), ("Pd", "Pd"), ("Pt3Pd", "Pd-Pt"), ("PtPd", "Pd-Pt"), ("Ni", "Ni"), ("NiS2", "Ni-S"),
         ("Ni3S2", "Ni-S"), ("CoSe", "Co-Se"), ("Co", "Co"), ("Te8Pd5Se2", "Pd-Se-Te"), ("RuO", None), ("Ru", "Ru")]
FACETS = ["(1,1,1)", "(1,0,0)", "(2,1,1)", "(1,1,0)"]


def _lowest(seed=0, ads="N"):
    rng = np.random.default_rng(seed)
    rows, bid = [], 0
    for formula, els in BULKS:
        if els is None:  # O is not an OC20 bulk element of the label files: skip
            continue
        for poly in range(2):  # two polymorphs of each composition
            bulk_effect = rng.normal(0, 1.0)
            for j, m in enumerate(FACETS):
                fr = D.fractions(formula)
                y = sum(x * {"Pt": -0.5, "Pd": 0.3, "Ni": -1.0, "S": 1.5, "Co": -0.8, "Se": 1.0, "Te": 1.2,
                             "Ru": -1.2}[e] for e, x in fr.items()) + 0.5 * bulk_effect + rng.normal(0, 0.05)
                split = "train" if bid % 4 else ("val_is" if j % 2 else "val_oos_bulk")
                rows.append({"ads": f"*{ads}", "surface_key": f"{bid}|{m}|0.0|True", "bulk_id": bid,
                             "bulk_symbols": formula, "composition": formula, "elements": els,
                             "class_name": "intermetallic" if "S" not in els and "Se" not in els else "non-metal",
                             "miller": m, "top": True, "split": split, "n_splits": 2 if (bid == 1 and j == 0) else 1,
                             "E_min": y})
            bid += 1
    return pd.DataFrame(rows)


@pytest.fixture
def T():
    return D.target_table({"N": _lowest(0, "N"), "H": _lowest(1, "H")}, "N")


def test_formula_parsing_and_fractions():
    assert D.parse_formula("Te8Pd5Se2") == {"Te": 8, "Pd": 5, "Se": 2}
    assert D.parse_formula("PtPd") == {"Pt": 1, "Pd": 1}
    assert D.fractions("Pt3Pd") == {"Pd": 0.25, "Pt": 0.75}
    with pytest.raises(ValueError):
        D.parse_formula("Pt-3")
    assert D.miller_numbers("(2,-1,1)") == (2, 4)


def test_element_table_covers_da1_and_oc20_extra():
    assert set(B.ELEMENTS) <= set(D.ELEMENTS) and set(D.OC20_EXTRA).isdisjoint(B.ELEMENTS)
    assert D.element_props("S")["n_val"] == 6 and D.element_props("Na")["n_val"] == 1
    assert D.element_props("Pt") == B.element_props("Pt")  # same values as DA1 for the shared metals
    assert D.missing_elements({"N": _lowest()}) == set()
    assert D.missing_elements({"N": pd.DataFrame({"bulk_symbols": ["UO2"]})}) == {"U", "O"}


def test_features_depend_on_own_row_only(T):
    low = _lowest()
    alone = pd.concat([D.features(low.iloc[[i]]) for i in range(len(low))])
    together = D.features(low)
    pd.testing.assert_frame_equal(alone, together)
    assert list(together.columns) == D.FEATURES
    assert not any(c.startswith("E_") for c in D.FEATURES)


def test_target_table_layout(T):
    assert {"surface", "y", "pair", "elements", "is_pure", "split", "n_splits", "E_N"} <= set(T.columns)
    assert not T.is_pure.any()
    assert T.E_N.notna().all()  # the N table is its own E_N here
    assert T.surface.is_unique


def test_group_folds_keep_groups_together(T):
    for split, col in D.GROUP_COLUMN.items():
        folds = D.group_folds(T, split, k=3, seed=0)
        tested = np.concatenate([f.test for f in folds])
        assert sorted(tested) == list(range(len(T)))  # every slab tested once
        for f in folds:
            assert set(T[col].iloc[f.train]).isdisjoint(set(T[col].iloc[f.test]))


def test_oc20_folds_use_only_single_split_slabs(T):
    folds = D.oc20_folds(T)
    assert [f.split for f in folds] == ["OC20 val, in domain", "OC20 val, out of domain"]
    for f in folds:
        assert (T.split.iloc[f.train] == "train").all()
        assert (T.split.iloc[f.test] == f.fold).all()
        assert (T.n_splits.iloc[np.r_[f.train, f.test]] == 1).all()
        assert set(f.train).isdisjoint(f.test)


def test_loeo_holds_element_out(T):
    for f in D.loeo_folds(T, elements=("Ni", "Pt"), min_test=1):
        assert all(f.fold in e for e in T.elements.iloc[f.test])
        assert not any(f.fold in e for e in T.elements.iloc[f.train])


def test_composition_interpolation_uses_one_element_bulks():
    T = pd.DataFrame({"elements": [("Pt",), ("Pd",), ("Pd", "Pt")],
                      "fractions": [{"Pt": 1.0}, {"Pd": 1.0}, {"Pd": 0.25, "Pt": 0.75}]})
    m = D.CompositionInterpolation().fit(T.iloc[:2], np.array([-1.0, 1.0]))
    assert m.predict(T.iloc[[2]])[0] == pytest.approx(0.25 * 1.0 + 0.75 * -1.0)


def test_ladder_runs_on_folds(T):
    folds = D.random_folds(T, 3, 0)[:1]
    fm, pred = B.run_folds(T, folds, D.model_ladder(), D.common_size(T), 0, keep_pred=True)
    assert set(fm.model) == {"mean", "1-NN", "element avg.", "comp. interp.", "ridge", "random forest",
                             "gradient boosting"}
    assert (fm.n_train == D.common_size(T)).all()
    assert len(pred) == 7 * len(folds[0].test)


def test_mate_gaps_see_the_bulk_effect(T):
    g = D.mate_gaps(T, n_random=5000).set_index("pairs")
    assert g.loc["same bulk", "median"] < g.loc["random pairs", "median"]


def test_ratio_independent():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 2, 400), rng.normal(0, 1, 300)
    r = D.ratio_independent(a, np.arange(400) // 4, b, np.arange(300) // 3, n_boot=500)
    assert r["ratio"] == pytest.approx(np.abs(a).mean() / np.abs(b).mean())
    assert r["lo"] < r["ratio"] < r["hi"]


def test_split_benchmark_with_oc20_panel_shares_model_slots():
    rng = np.random.default_rng(0)
    rows = [{"target": t, "split": s, "model": m, "MAE": rng.uniform(0.1, 1.0)}
            for t in ("H", "N", "NH") for s in ("random", "grouped (pair)") for m in ("mean", "ridge")
            for _ in range(3)]
    fm = pd.DataFrame(rows)
    da3 = pd.DataFrame([{"split": s, "model": m, "MAE": rng.uniform(0.3, 1.5)}
                        for s in ("random", "grouped (bulk)", "OC20 val, out of domain") for m in ("mean",)
                        for _ in range(3)])
    fig, _ = FA.figure_split_benchmark(fm, da3=da3, strict=False, save=False)
    try:
        assert len(fig.axes) == 4
        labelled = [ax for ax in fig.axes if any(t.get_text() for t in ax.get_xticklabels())]
        assert labelled == [fig.axes[-1]]  # one tick row, under the OC20 panel, serves every panel
        texts = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "grouped by bulk" in texts and "OC20 out of domain" in texts
        d_texts = [t.get_text() for t in fig.axes[-1].texts]
        assert "OC20" in d_texts  # data set named in panel d
        assert d_texts.count("n.a.") == 1  # the ridge slot has no OC20 result
        assert texts.count("random") == 1
    finally:
        plt.close(fig)


def test_split_benchmark_marks_a_model_missing_from_one_target():
    rng = np.random.default_rng(1)
    rows = [{"target": t, "split": "random", "model": m, "MAE": rng.uniform(0.1, 1.0)}
            for t in ("H", "N", "NH") for m in ("mean", "ridge") for _ in range(3)]
    rows += [{"target": "NH", "split": "random", "model": "N scaling", "MAE": rng.uniform(0.1, 1.0)}
             for _ in range(3)]  # the scaling baseline exists for E_NH only
    fig, _ = FA.figure_split_benchmark(pd.DataFrame(rows), strict=False, save=False)
    try:
        counts = [[t.get_text() for t in ax.texts].count("n.a.") for ax in fig.axes]
        assert counts == [1, 1, 0]  # panels a and b mark the empty scaling slot, panel c has data there
    finally:
        plt.close(fig)
