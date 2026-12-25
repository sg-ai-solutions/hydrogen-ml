"""Tests for hydrogen_ml.da1_bench on small synthetic label tables shaped like the da1_labels output (lowest_sites_flags.csv)."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import da1 as D1
from hydrogen_ml import da1_bench as B

METALS = ["Ag", "Co", "Cu", "Fe", "Ni", "Pd", "Pt", "Ru"]


def _labels(metals=METALS, ads="N", seed=0, drop_pure=()):
    """A synthetic label table: every pure metal and every AB, A3B, AB3 of the metals, with an additive label."""
    rng = np.random.default_rng(seed)
    base = {m: v for m, v in zip(metals, np.linspace(-2.0, 2.0, len(metals)))}
    names = [D1.surface_name({m: 12}) for m in metals if m not in drop_pure]
    for a, b in combinations(sorted(metals), 2):
        names += [D1.surface_name({a: 6, b: 6}), D1.surface_name({a: 9, b: 3}), D1.surface_name({a: 3, b: 9})]
    rows = []
    for s in names:
        info = D1.surface_info(s)
        y = sum(n / 12 * base[e] for e, n in D1.parse_composition(s)) + rng.normal(0, 0.05)
        rows.append({"ads": ads, "surface": s, "stype": info["stype"], "pair": info["pair"], "E_min": y,
                     "E_min_kept": y})
    return pd.DataFrame(rows)


def test_features_shape_and_no_leak():
    lab = _labels()
    X = B.features(lab.surface)
    assert X.shape == (len(lab), len(B.FEATURES)) and list(X.columns) == B.FEATURES
    assert X.notna().all().all()
    # each row depends on the surface name only: alone, in bulk or in another order, same values
    one = B.features(["Pt3Ru9"])
    assert np.allclose(one.to_numpy(), X.loc[["Pt3Ru9"]].to_numpy())
    assert np.allclose(B.features(lab.surface[::-1]).loc[X.index].to_numpy(), X.to_numpy())
    # labels never enter: changing every label leaves the target table's features unchanged
    T1 = B.target_table(lab, "N")
    T2 = B.target_table(lab.assign(E_min_kept=lab.E_min_kept * -3 + 7), "N")
    assert np.allclose(T1[B.FEATURES].to_numpy(), T2[B.FEATURES].to_numpy())


def test_feature_values():
    f = B.surface_features("Pt3Ru9")  # Ru majority: 9/12 Ru (Z 44), 3/12 Pt (Z 78)
    assert f["mean_Z"] == pytest.approx(0.75 * 44 + 0.25 * 78)
    assert f["min_Z"] == 44 and f["spread_Z"] == 34 and f["x_minority"] == 0.25
    assert f["is_L1_2"] == 1 and f["is_A1"] == 0
    p = B.surface_features("Pt12")
    assert p["spread_chi"] == 0 and p["x_minority"] == 0 and p["is_A1"] == 1
    assert len(B.ELEMENTS) == 37 and B.element_props("Bi")["n_val"] == 5 and B.element_props("Fe")["n_val"] == 8


def _disjoint_and_pure(T, folds):
    pure = set(np.where(T.is_pure)[0])
    for f in folds:
        assert not set(f.train) & set(f.test)
        assert not set(f.test) & pure  # pure metals are never test surfaces


def test_random_and_pair_folds():
    T = B.target_table(_labels(), "N")
    alloys = set(np.where(~T.is_pure)[0])
    for folds in (B.random_folds(T, 5, 1), B.pair_folds(T, 5, 1)):
        _disjoint_and_pure(T, folds)
        assert sorted(np.concatenate([f.test for f in folds])) == sorted(alloys)  # each alloy tested once
        for f in folds:
            assert set(np.where(T.is_pure)[0]) <= set(f.train)
    for f in B.pair_folds(T, 5, 1):
        assert not set(T.pair.iloc[f.train]) & set(T.pair.iloc[f.test])  # no element pair on both sides


def test_loeo_folds():
    T = B.target_table(_labels(), "N")
    folds = B.loeo_folds(T, ["Ni", "Co", "Xx"], min_test=1)
    assert [f.fold for f in folds] == ["Ni", "Co"]
    _disjoint_and_pure(T, folds)
    for f in folds:
        assert all(f.fold not in els for els in T.elements.iloc[f.train])  # held-out element absent, pure too
        assert all(f.fold in els for els in T.elements.iloc[f.test])
        assert len(f.test) == 3 * (len(METALS) - 1)


def test_loco_and_value_range():
    T = B.target_table(_labels(), "N")
    folds = B.loco_folds(T, ks=[2, 3])
    assert len(folds) == 5
    _disjoint_and_pure(T, folds)
    for k in (2, 3):
        te = np.concatenate([f.test for f in folds if f.meta["k"] == k])
        assert sorted(te) == sorted(np.where(~T.is_pure)[0])
    (vr,) = B.value_range_fold(T, q=0.1)
    _disjoint_and_pure(T, [vr])
    y = T.y.to_numpy()
    assert y[vr.test].min() <= vr.meta["lo"] and y[vr.test].max() >= vr.meta["hi"]
    inner = y[np.setdiff1d(vr.train, np.where(T.is_pure)[0])]
    assert inner.min() > vr.meta["lo"] and inner.max() < vr.meta["hi"]


def test_equal_training_size():
    T = B.target_table(_labels(), "N")
    n = B.common_alloy_size(T)
    rng = np.random.default_rng(0)
    folds = B.random_folds(T, 5, 0) + B.pair_folds(T, 5, 0) + B.loeo_folds(T, min_test=1) + B.value_range_fold(T)
    sizes = set()
    for f in folds:
        tr, short = B.subsample_train(T, f.train, n, rng)
        assert not short and set(tr) <= set(f.train)
        assert (~T.is_pure.iloc[tr]).sum() == n
        assert set(np.where(T.is_pure)[0]) & set(f.train) <= set(tr)  # every pure metal of the pool kept
        sizes.add(int((~T.is_pure.iloc[tr]).sum()))
    assert sizes == {n}
    fm, _ = B.run_folds(T, B.pair_folds(T, 5, 0), {"mean": B.model_ladder()["mean"]}, n, 0)
    assert set(fm.n_train_alloys) == {n}


def test_metrics_known_inputs():
    m = B.metrics([0.0, 1.0, 2.0, 3.0], [0.5, 1.0, 2.0, 2.0])
    assert m["MAE"] == pytest.approx(0.375) and m["RMSE"] == pytest.approx(np.sqrt(1.25 / 4))
    assert m["bias"] == pytest.approx(-0.125) and m["max_err"] == pytest.approx(1.0)
    assert B.metrics([0, 1, 2], [1, 3, 5])["slope"] == pytest.approx(2.0)


def test_window_precision_recall():
    w = B.window_pr([-0.5, -0.2, 0.5, -2.0, -1.0], [-0.4, 0.3, -0.1, -0.9, -3.0])
    # truly inside: -0.5, -0.2, -1.0 (bound included); predicted inside: -0.4, -0.1, -0.9
    assert w["n_true"] == 3 and w["n_pred"] == 3 and w["tp"] == 1
    assert w["precision"] == pytest.approx(1 / 3) and w["recall"] == pytest.approx(1 / 3)
    assert np.isnan(B.window_pr([5.0], [5.0])["precision"])


def test_composition_interpolation_toy():
    lab = pd.DataFrame({"ads": "N", "surface": ["Pt12", "Ru12", "Ni12", "Pt6Ru6"], "stype": ["A1", "A1", "A1", "L1_0"],
                        "pair": ["Pt", "Ru", "Ni", "Pt-Ru"], "E_min": [1.0, -1.0, 0.0, 0.2],
                        "E_min_kept": [1.0, -1.0, np.nan, 0.2]})  # Ni12 has no label, as in DA1
    T = B.target_table(lab, "N")
    assert list(T.surface) == ["Pt12", "Pt6Ru6", "Ru12"]
    m = B.CompositionInterpolation().fit(T, T.y.to_numpy())
    test = B.target_table(pd.DataFrame({"ads": "N", "surface": ["Pt3Ru9", "Ni6Pt6", "Pt9Ru3"],
                                        "stype": ["L1_2", "L1_0", "L1_2"], "pair": ["Pt-Ru", "Ni-Pt", "Pt-Ru"],
                                        "E_min": 0.0, "E_min_kept": 0.0}), "N")
    p = dict(zip(test.surface, m.predict(test)))
    assert p["Pt3Ru9"] == pytest.approx(0.25 * 1.0 + 0.75 * -1.0)
    assert p["Pt9Ru3"] == pytest.approx(0.75 * 1.0 + 0.25 * -1.0)
    # no pure Ni: Ni falls back to the training mean (no training surface has Ni); Pt uses its pure value
    assert p["Ni6Pt6"] == pytest.approx(0.5 * T.y.mean() + 0.5 * 1.0)
    ea = B.ElementAverage().fit(T, T.y.to_numpy())
    assert ea.val["Pt"] == pytest.approx(0.6) and ea.val["Ru"] == pytest.approx(-0.4)


def test_scaling_and_ladder_runs():
    n = _labels(ads="N")
    nh = n.assign(ads="NH", E_min=0.5 * n.E_min - 0.3, E_min_kept=0.5 * n.E_min - 0.3)  # exact scaling E_NH(E_N)
    lab = pd.concat([n, nh], ignore_index=True)
    T = B.target_table(lab, "NH")
    s = B.NScaling().fit(T, T.y.to_numpy())
    assert s.b == pytest.approx(0.5) and s.a == pytest.approx(-0.3)
    fm, pred = B.run_folds(T, B.pair_folds(T, 3, 0), B.model_ladder(with_scaling=True), B.common_alloy_size(T), 0,
                           keep_pred=True)
    assert set(fm.model) == set(B.MODEL_ORDER)
    assert fm[fm.model == "N scaling"].MAE.max() < 1e-9
    err = B.pooled_errors(pred)
    assert len(err) == len(T[~T.is_pure]) * len(B.MODEL_ORDER)


def test_ratio_bootstrap():
    rng = np.random.default_rng(0)
    e = np.abs(rng.normal(size=200))
    g = np.repeat(np.arange(50), 4)
    r = B.ratio_bootstrap(2 * e, e, g, n_boot=200)
    assert r["ratio"] == pytest.approx(2.0) and r["lo"] == pytest.approx(2.0) and r["hi"] == pytest.approx(2.0)
    r = B.ratio_bootstrap(e + rng.normal(0, 0.3, 200), e, g, n_boot=500)
    assert r["lo"] < r["ratio"] < r["hi"]


def test_relative_to_mean_and_ratio_by_seed():
    rows = [("H", "random", "mean", 0, 1.0), ("H", "random", "tree", 0, 0.2), ("H", "hard", "mean", 0, 2.0),
            ("H", "hard", "tree", 0, 0.6), ("H", "random", "tree", 1, 0.4), ("H", "hard", "tree", 1, 0.4),
            ("H", "random", "mean", 1, 1.0), ("H", "hard", "mean", 1, 2.0)]
    fm = pd.DataFrame(rows, columns=["target", "split", "model", "seed", "MAE"]).assign(n=10)
    r = B.relative_to_mean(fm).set_index(["split", "model"])
    assert r.loc[("hard", "tree"), "vs_mean"] == pytest.approx(0.25)
    assert r.loc[("hard", "tree"), "ratio"] == pytest.approx(0.5 / 0.3)
    assert r.loc[("hard", "tree"), "ratio_vs_mean"] == pytest.approx(0.25 / 0.3)
    s = B.ratio_by_seed(fm, "hard").set_index("model")
    assert s.loc["tree", "min"] == pytest.approx(1.0) and s.loc["tree", "max"] == pytest.approx(3.0) and s.loc["tree", "size"] == 2


def test_ratio_bootstrap_resamples_groups_not_rows():
    # every row of one group has the same errors: the interval must not shrink when the rows are repeated
    rng = np.random.default_rng(0)
    a, b = 1 + rng.random(20), 1 + rng.random(20)
    one = B.ratio_bootstrap(a, b, np.arange(20), n_boot=2000)
    many = B.ratio_bootstrap(np.repeat(a, 50), np.repeat(b, 50), np.repeat(np.arange(20), 50), n_boot=2000)
    assert many["ratio"] == pytest.approx(one["ratio"])
    assert many["hi"] - many["lo"] == pytest.approx(one["hi"] - one["lo"])
