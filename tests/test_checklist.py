"""Tests for hydrogen_ml.checklist (and the DA1 helpers of hydrogen_ml.da1_pitfalls) on small synthetic data, no data files.
Each check is run at least once on a case that must pass and once on a case that must fail."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from hydrogen_ml import checklist as C
from hydrogen_ml import da1 as D1
from hydrogen_ml import da1_bench as B
from hydrogen_ml import da1_pitfalls as P

RESULT_KEYS = {"item", "check", "passed", "number", "detail"}


def _kfold(n, k=5, seed=0):
    f = np.random.default_rng(seed).permutation(n) % k
    idx = np.arange(n)
    return [(idx[f != i], idx[f == i]) for i in range(k)]


def _linear(n=300, p=4, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = X.to_numpy() @ np.arange(1, p + 1) + rng.normal(0, noise, n)
    return X, y


class Cols:
    """A model factory taking a column list, as `random_feature_floor` needs."""

    def __init__(self, cols, est=None):
        self.cols, self.est = list(cols), est or LinearRegression()

    def fit(self, X, y):
        self.est.fit(X[self.cols].to_numpy(), y)
        return self

    def predict(self, X):
        return self.est.predict(X[self.cols].to_numpy())


def _check(r, item, passed):
    assert RESULT_KEYS <= set(r) and r["item"] == item and r["passed"] is passed and r["item"] in C.ITEMS
    assert isinstance(r["number"], float)


def test_test_set_disjoint():
    folds = _kfold(50)
    _check(C.test_set_disjoint(folds), "Test set", True)
    bad = C.test_set_disjoint(folds, tuning_idx=folds[0][1][:3])  # three test rows were used for tuning
    _check(bad, "Test set", False)
    assert bad["number"] == 3
    overlap = [(np.arange(10), np.arange(8, 12))]
    assert C.test_set_disjoint(overlap)["number"] == 2


def test_preprocessing_inside_folds():
    X, _ = _linear()
    folds = _kfold(len(X))
    clean = [StandardScaler().fit(X.to_numpy()[tr]) for tr, _ in folds]
    _check(C.preprocessing_inside_folds(StandardScaler, X, folds, clean), "Preprocessing", True)
    leaky = [StandardScaler().fit(X.to_numpy())] * len(folds)  # fitted on all rows, test rows included
    r = C.preprocessing_inside_folds(StandardScaler, X, folds, leaky)
    _check(r, "Preprocessing", False)
    assert r["number"] > 1e-6
    with pytest.raises(ValueError):
        C.preprocessing_inside_folds(StandardScaler, X, folds, clean[:2])


def test_row_local_features():
    names = ["Pt12", "Pt3Ru9", "Ag6Cu6", "Co9Ni3", "Fe3Pd9"]
    _check(C.row_local_features(B.features, names), "Preprocessing", True)

    def centred(items):  # uses a statistic of the whole batch: not row-local
        f = B.features(items)
        return f - f.mean()

    r = C.row_local_features(centred, names)
    _check(r, "Preprocessing", False)
    assert r["number"] > 0


def test_feature_selection_inside_folds():
    X, y = _linear(p=6)
    folds = _kfold(len(X))
    sel = lambda: SelectKBest(f_regression, k=3)  # noqa: E731
    inside = [sel().fit(X.to_numpy()[tr], y[tr]).get_support() for tr, _ in folds]
    _check(C.feature_selection_inside_folds(sel, X, y, folds, inside), "Feature selection", True)
    wrong = [0, 1, 2]  # one fixed list that is not what the selector picks (columns 3-5 carry the most signal)
    r = C.feature_selection_inside_folds(sel, X, y, folds, wrong)
    _check(r, "Feature selection", False)
    assert r["number"] == len(folds)
    _check(C.feature_selection_inside_folds(None, X, y, folds, wrong), "Feature selection", True)


def test_groups_across_split():
    groups = np.repeat(np.arange(20), 3)  # 20 groups of 3 rows
    idx = np.arange(len(groups))
    by_group = [(idx[groups % 5 != i], idx[groups % 5 == i]) for i in range(5)]
    _check(C.groups_across_split(groups, by_group), "Dependence", True)
    r = C.groups_across_split(groups, _kfold(len(groups)), item="Duplicates")
    _check(r, "Duplicates", False)
    assert r["number"] > 0 and 0 < r["share_test_rows"] <= 1
    # multi-valued groups: alloys share elements even when their pairs are kept apart
    els = [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")]
    r = C.groups_across_split(els, [(np.array([0, 1]), np.array([2, 3]))], name="element")
    assert r["number"] == 2 and r["n_groups"] == 4  # B and C on both sides; D only in test, A only in training
    assert r["share_test_rows"] == 1.0


def test_duplicate_labels():
    X, y = _linear(n=40)
    _check(C.duplicate_labels(X, y), "Duplicates", True)
    Xd = pd.concat([X, X.iloc[:5]], ignore_index=True)  # five exact input copies, labels nearly the same
    yd = np.r_[y, y[:5] + 0.001]
    r = C.duplicate_labels(Xd, yd)
    _check(r, "Duplicates", False)
    assert r["number"] == 10 and r["dup_clusters"] == 5 and r["clusters_labels_within_tol"] == 5
    together = [(np.arange(5, 40), np.r_[np.arange(5), np.arange(40, 45)])]  # copies with their originals
    _check(C.duplicate_labels(Xd, yd, together), "Duplicates", True)
    apart = [(np.arange(0, 40), np.arange(40, 45))]  # each copy's twin in training
    r = C.duplicate_labels(Xd, yd, apart)
    _check(r, "Duplicates", False)
    assert r["number"] == 5


def test_illegitimate_feature_scan():
    X, y = _linear()
    _check(C.illegitimate_feature_scan(X, y), "Illegitimate inputs", True)
    Xl = X.assign(other_dft=y * 0.8 + 0.01)  # another output of the same system, almost the target
    r = C.illegitimate_feature_scan(Xl, y)
    _check(r, "Illegitimate inputs", False)
    assert r["flagged"] == ["other_dft"]
    r = C.illegitimate_feature_scan(X, y, known_outputs=["x0"])  # named, even if weakly correlated
    assert r["flagged"] == ["x0"] and not r["passed"]


def test_baselines_present():
    _check(C.baselines_present({"mean": 1.0, "ridge": 0.5, "gbm": 0.3}, "gbm"), "Baselines", True)
    r = C.baselines_present({"mean": 1.0, "ridge": 0.2, "gbm": 0.3}, "gbm")
    _check(r, "Baselines", False)
    assert r["number"] == pytest.approx(1.5) and r["best_baseline"] == "ridge"
    _check(C.baselines_present({"ridge": 0.5, "gbm": 0.3}, "gbm"), "Baselines", False)  # no mean model


def test_seed_spread_and_per_group_errors():
    r = C.seed_spread([0.30, 0.31, 0.29, 0.32, 0.30])
    _check(r, "Uncertainty", True)
    assert r["number"] == pytest.approx(0.03)
    _check(C.seed_spread([0.30]), "Uncertainty", False)
    y = np.zeros(40)
    groups = [("A", "B")] * 10 + [("A", "C")] * 10 + [("B", "C")] * 10 + [("D",)] * 10
    _check(C.per_group_errors(y, np.full(40, 0.1), groups), "Uncertainty", True)
    yhat = np.r_[np.full(30, 0.1), np.full(10, 2.0)]  # group D is badly predicted
    r = C.per_group_errors(y, yhat, groups)
    _check(r, "Uncertainty", False)
    assert r["table"].group.iloc[0] == "D" and r["number"] == pytest.approx(2.0 / yhat.mean())


def test_label_noise_floor():
    r = C.label_noise_floor(0.30, 0.07)
    _check(r, "Label quality", True)
    assert r["number"] == pytest.approx(0.30 / 0.07)
    _check(C.label_noise_floor(0.05, 0.07), "Label quality", False)


def test_y_randomisation():
    X, y = _linear()
    folds = _kfold(len(X))
    r = C.y_randomisation(LinearRegression, X, y, folds)
    _check(r, "Controls", True)
    assert r["number"] > 5 and r["mae_shuffled"] >= 0.9 * r["mae_mean"]

    class Memoriser:  # "model" that ignores the labels it is given and returns the truth: must fail the control
        def fit(self, X, y_):
            return self

        def predict(self, Xte):
            return y[Xte.index.to_numpy()]

    r = C.y_randomisation(Memoriser, X, y, folds, n_shuffles=1)
    _check(r, "Controls", False)


def test_random_feature_floor():
    X, y = _linear(p=3, noise=0.1)
    folds = _kfold(len(X))[:2]
    r = C.random_feature_floor(lambda c: Cols(c), X, y, folds, X.columns, n_random=3, n_repeats=2)
    _check(r, "Controls", True)
    assert r["number"] == 3 and set(r["table"].feature) == {"x0", "x1", "x2", "random_0", "random_1", "random_2"}
    noise = np.random.default_rng(1).normal(size=len(X))  # labels unrelated to every feature
    gb = lambda c: Cols(c, HistGradientBoostingRegressor(max_iter=30, random_state=0))  # noqa: E731
    r = C.random_feature_floor(gb, X, noise, folds, X.columns, n_random=10, n_repeats=2)
    _check(r, "Controls", False)


def test_checklist_table():
    t = C.checklist_table([C.label_noise_floor(0.3, 0.07), C.seed_spread([1, 2, 3, 4, 5])])
    assert list(t.columns) == ["item", "question", "check", "passed", "number", "detail", "sources"]
    assert t.passed.tolist() == [True, True] and "moon_2025_catbench" in t.sources.iloc[0]
    with pytest.raises(ValueError):
        C._result("Not an item", "x", True, 0, "")


# --- DA1 helpers ----------------------------------------------------------------------------------------------------
METALS = ["Ag", "Co", "Cu", "Pd", "Pt", "Ru"]


def _target(seed=0):
    rng = np.random.default_rng(seed)
    base = dict(zip(METALS, np.linspace(-2, 2, len(METALS))))
    names = [D1.surface_name({m: 12}) for m in METALS]
    for a, b in combinations(METALS, 2):
        names += [D1.surface_name({a: 6, b: 6}), D1.surface_name({a: 9, b: 3}), D1.surface_name({a: 3, b: 9})]
    rows = []
    for s in names:
        i = D1.surface_info(s)
        y = sum(n / 12 * base[e] for e, n in D1.parse_composition(s)) + rng.normal(0, 0.05)
        rows.append({"ads": "N", "surface": s, "stype": i["stype"], "pair": i["pair"], "E_min": y, "E_min_kept": y})
    return B.target_table(pd.DataFrame(rows), "N")


def test_site_rows_and_folds():
    rt = pd.DataFrame({"surface": ["Pt12", "Pt12", "Pt3Ru9", "Pt3Ru9", "Pt3Ru9", "Pt12"],
                       "product": ["N*", "N*_1", "N*", "N*_2", "H*", "2N*"], "E": [1.0, 1.5, 0.2, 0.4, 0.0, 2.0]})
    checks = pd.DataFrame({"surface": ["Pt12", "Pt12", "Pt3Ru9", "Pt3Ru9"], "ads": "N", "site_n": [0, 1, 0, 2],
                           "flagged": [False, True, False, False]})
    S = P.site_rows(rt, checks, "N")
    assert S.surface.tolist() == ["Pt12", "Pt3Ru9", "Pt3Ru9"] and S.n_sites.tolist() == [1, 2, 2]
    assert len(P.site_rows(rt, checks, "N", drop_flagged=False)) == 4
    S = pd.DataFrame({"surface": np.repeat([f"s{i}" for i in range(30)], 3)})
    for f in P.site_folds(S, 5, 0, by="surface"):
        assert not set(S.surface.iloc[f.train]) & set(S.surface.iloc[f.test])
    folds = P.site_folds(S, 5, 0)
    assert sorted(np.concatenate([f.test for f in folds]).tolist()) == list(range(len(S)))
    # twins: same surface, energies chaining within 0.01 eV
    T2 = pd.DataFrame({"surface": ["a", "a", "a", "b", "b"], "y": [0.0, 0.005, 0.5, 0.0, 0.002]})
    tw = P.site_twins(T2)
    assert tw[0] == tw[1] != tw[2] and tw[3] == tw[4] != tw[0]
    fold = [B.Fold("x", "0", np.array([0, 3]), np.array([1, 2, 4]))]
    assert P.twin_in_training(tw, fold)[[1, 2, 4]].tolist() == [True, False, True]


def test_pair_mates_pure_feature_and_topk():
    T = _target()
    d = P.pair_mate_differences(T, n_random=2000)
    assert d["n_mate_pairs"] == 3 * 15 and d["median_mates"] < d["median_random"]
    folds = P.all_surface_folds(T, 5, 0)
    assert set(np.where(T.is_pure)[0]) <= set(np.concatenate([f.test for f in folds]))
    leaky = P.pure_interp_feature(T, np.arange(len(T)))
    pure = np.where(T.is_pure)[0]
    assert np.allclose(leaky[pure], T.y.to_numpy()[pure])  # the leaky feature is the label of a pure metal
    tr = folds[0].train
    clean = P.pure_interp_feature(T, tr)
    held = np.intersect1d(pure, folds[0].test)
    assert len(held) and not np.allclose(clean[held], T.y.to_numpy()[held])
    sv = P.elements_seen_in_training(T, B.pair_folds(T, 5, 0))
    assert sv["test_elements_unseen"] == 0 and sv["share_test_both_elements_seen"] == 1.0
    assert len(P.nn_distance(T, B.random_folds(T, 5, 0))) == int((~T.is_pure).sum())
    top = P.top_k_window(T.surface, T.y, set(T.surface[:10]), k=5)
    assert len(top) == 5 and top.dist_centre.is_monotonic_increasing
    g = P.dft_experiment_gap()
    assert g.eV.between(0.1, 0.65).all()


def test_duplicate_labels_see_through_a_negative_zero():
    X = np.array([[0.0, 1.0], [-1e-12, 1.0], [2.0, 1.0]])
    assert C.duplicate_labels(X, np.zeros(3))["number"] == 2
