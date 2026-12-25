"""A leakage and reporting checklist as code: one check per item.

Each function checks one item of the sheet on any dataset and returns a small dict

    {"item": <checklist row>, "check": <function name>, "passed": bool, "number": float, "detail": str, ...}

so that a list of results becomes one table (`checklist_table`). The functions know nothing about catalysts: they take
index arrays, label vectors, feature tables and model factories. A "fold" is anything with `train` and `test` index
arrays (e.g. `hydrogen_ml.da1_bench.Fold`) or a `(train, test)` pair. A model factory returns an object with
`fit(X, y)` and `predict(X)`; X may be a pandas DataFrame (rows taken with `iloc`) or a numpy array.

Items (ten rows, after `kapoor_2023_leakage` and `artrith_2021_best`, plus the controls):

| Item               | Function(s)                                           |
|--------------------|-------------------------------------------------------|
| Test set           | `test_set_disjoint`                                   |
| Preprocessing      | `preprocessing_inside_folds`, `row_local_features`    |
| Feature selection  | `feature_selection_inside_folds`                      |
| Duplicates         | `duplicate_labels`, `groups_across_split`             |
| Illegitimate inputs| `illegitimate_feature_scan`                           |
| Dependence         | `groups_across_split`                                 |
| Baselines          | `baselines_present`                                   |
| Uncertainty        | `seed_spread`, `per_group_errors`                     |
| Label quality      | `label_noise_floor`                                   |
| Controls           | `y_randomisation`, `random_feature_floor`             |

Thresholds marked "(our pick)" are our choices, not rules from the literature.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

# Item -> question -> sources (bib keys).
ITEMS = {
    "Test set": ("Is there a held-out test set never used for tuning or feature selection?",
                 ("kapoor_2023_leakage",)),
    "Preprocessing": ("Are scalers, filters and imputation fitted on training data only?",
                      ("kapoor_2023_leakage", "toyao_2019_machine")),
    "Feature selection": ("Is feature selection done inside each training fold?",
                          ("xing_2022_data", "takigawa_2016_machine")),
    "Duplicates": ("Are near-duplicates (sites of one slab, one composition) all on one side of the split?",
                   ("back_2019_design", "li_2024_md", "xu_2023_small")),
    "Illegitimate inputs": ("Does any input contain the target or a DFT result of the test system?",
                            ("back_2019_convolutional", "tran_2020_methods")),
    "Dependence": ("Does the split follow the question (new pair, new element, new region)?",
                   ("roberts_2017_cross", "meredig_2018_machine", "sheridan_2013_time")),
    "Baselines": ("Are trivial and simple baselines reported under the same split?",
                  ("dunn_2020_benchmarking", "artrith_2021_best", "toyao_2019_machine")),
    "Uncertainty": ("Are the spread over seeds and the errors per group reported?",
                    ("dunn_2020_benchmarking", "omee_2024_structure")),
    "Label quality": ("Is the label-noise floor stated, and is the error compared with it?",
                      ("moon_2025_catbench", "araujo_2022_adsorption", "wellendorff_2015_benchmark")),
    "Controls": ("Does the model fail on shuffled labels, and do its features beat random ones?",
                 ("toyao_2019_machine", "zahrt_2020_cautionary", "williams_2019_enabling")),
}


def _result(item: str, check: str, passed: bool, number: float, detail: str, **extra) -> dict:
    if item not in ITEMS:
        raise ValueError(f"unknown item {item!r}")
    return {"item": item, "check": check, "passed": bool(passed), "number": float(number), "detail": detail, **extra}


def _pairs(folds) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for f in folds:
        tr, te = (f.train, f.test) if hasattr(f, "train") else f
        out.append((np.asarray(tr, int), np.asarray(te, int)))
    return out


def _take(X, idx):
    return X.iloc[idx] if isinstance(X, (pd.DataFrame, pd.Series)) else np.asarray(X)[idx]


def _mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def _as_sets(groups) -> list[frozenset]:
    """Each row's groups as a set: a scalar is one group; a tuple, list or set (e.g. the elements of an alloy) is a
    row that belongs to several groups."""
    return [frozenset(g) if isinstance(g, (tuple, list, set, frozenset)) else frozenset([g]) for g in groups]


def checklist_table(results: Iterable[dict]) -> pd.DataFrame:
    """One row per check: item, question, check, passed, number, detail, sources."""
    rows = []
    for r in results:
        q, src = ITEMS[r["item"]]
        rows.append({"item": r["item"], "question": q, "check": r["check"], "passed": r["passed"],
                     "number": r["number"], "detail": r["detail"], "sources": "; ".join(src)})
    return pd.DataFrame(rows)


# --- Test set ------------------------------------------------------------------------------------------------------
def test_set_disjoint(folds, tuning_idx=()) -> dict:
    """No test row is in the training rows of its fold, nor among rows used to tune hyperparameters or select
    features (`tuning_idx`). number = test rows that leak (0 = pass)."""
    tune = set(np.asarray(tuning_idx, int).tolist())
    bad = 0
    for tr, te in _pairs(folds):
        bad += len(set(te.tolist()) & (set(tr.tolist()) | tune))
    return _result("Test set", "test_set_disjoint", bad == 0, bad,
                   f"{bad} test rows also used for training or tuning, over {len(_pairs(folds))} folds")


test_set_disjoint.__test__ = False  # not a pytest test, despite its name


# --- Preprocessing -------------------------------------------------------------------------------------------------
def preprocessing_inside_folds(make_transformer: Callable, X, folds, fitted: list, atol: float = 1e-9) -> dict:
    """The transformer a pipeline used in each fold (`fitted`, one per fold, in fold order) must behave like one fitted
    on that fold's training rows only. Each is compared with a fresh `make_transformer().fit(X[train])` on the test
    rows. number = largest absolute difference of the transformed test rows (0 = pass)."""
    worst = 0.0
    pairs = _pairs(folds)
    if len(fitted) != len(pairs):
        raise ValueError("one fitted transformer per fold is needed")
    for (tr, te), used in zip(pairs, fitted):
        fresh = make_transformer().fit(np.asarray(_take(X, tr), float))
        xt = np.asarray(_take(X, te), float)
        worst = max(worst, float(np.max(np.abs(fresh.transform(xt) - used.transform(xt)))))
    return _result("Preprocessing", "preprocessing_inside_folds", worst <= atol, worst,
                   f"largest difference between the transformer used and one fitted on the training rows: {worst:.3g}")


def row_local_features(feature_fn: Callable, items, n_check: int = 50, atol: float = 1e-12) -> dict:
    """Features that need no fitting: each row must depend on its own item only (computed alone or in bulk, the
    same values), so no statistic of the test set can enter. `feature_fn(list_of_items)` returns a DataFrame.
    number = rows that differ (0 = pass)."""
    items = list(items)
    bulk = feature_fn(items)
    step = max(1, len(items) // n_check)
    idx = list(range(0, len(items), step))
    alone = pd.concat([feature_fn([items[i]]) for i in idx])
    diff = np.abs(bulk.iloc[idx].to_numpy(float) - alone.to_numpy(float)).max(axis=1)
    bad = int((diff > atol).sum())
    return _result("Preprocessing", "row_local_features", bad == 0, bad,
                   f"{bad} of {len(idx)} rows change when the features are computed alone instead of in bulk")


# --- Feature selection ---------------------------------------------------------------------------------------------
def feature_selection_inside_folds(make_selector: Callable | None, X, y, folds, used) -> dict:
    """The feature set used in each fold must be the one a selector fitted on that fold's training rows picks.
    `used`: one boolean mask (or index list) per fold, or a single fixed list for all folds. With make_selector None
    the feature list was fixed before any label was seen: this is the user's declaration, reported as such, not a
    check. number = folds whose features differ (0 = pass)."""
    pairs = _pairs(folds)
    if make_selector is None:
        return _result("Feature selection", "feature_selection_inside_folds", True, 0,
                       "declared, not checked: fixed feature list, chosen before any fit (no data-driven selection)")
    n_col = np.asarray(_take(X, pairs[0][0])).shape[1]
    used = [used] * len(pairs) if np.ndim(used[0]) == 0 else list(used)

    def mask(u):
        u = np.asarray(u)
        if u.dtype == bool:
            return u
        m = np.zeros(n_col, bool)
        m[u] = True
        return m

    bad = 0
    for (tr, _), u in zip(pairs, used):
        sel = make_selector().fit(np.asarray(_take(X, tr), float), np.asarray(_take(y, tr), float))
        bad += int(not np.array_equal(sel.get_support(), mask(u)))
    return _result("Feature selection", "feature_selection_inside_folds", bad == 0, bad,
                   f"{bad} of {len(pairs)} folds use features other than those selected on their training rows")


# --- Duplicates and dependence -------------------------------------------------------------------------------------
def groups_across_split(groups, folds, item: str = "Dependence", name: str = "group") -> dict:
    """Do groups appear on both sides of a split? A row may belong to several groups (tuple of elements).
    number = distinct groups found in the test rows of a fold and in that fold's training rows (0 = pass);
    `share_test_rows` = share of test rows with at least one group seen in training."""
    g = _as_sets(groups)
    both, seen_rows, n_test = set(), 0, 0
    for tr, te in _pairs(folds):
        g_tr = set().union(*[g[i] for i in tr]) if len(tr) else set()
        g_te = set().union(*[g[i] for i in te]) if len(te) else set()
        both |= g_tr & g_te
        seen_rows += sum(bool(g[i] & g_tr) for i in te)
        n_test += len(te)
    n_groups = len(set().union(*g)) if g else 0
    share = seen_rows / n_test if n_test else np.nan
    return _result(item, "groups_across_split", len(both) == 0, len(both),
                   f"{len(both)} of {n_groups} {name}s on both sides of a fold; {share:.0%} of test rows share a "
                   f"{name} with training", share_test_rows=share, n_groups=n_groups)


def duplicate_labels(X, y, folds=None, decimals: int = 9, tol_y: float = 0.01) -> dict:
    """Rows with identical inputs (feature vectors equal after rounding to `decimals`). Without folds: number = rows
    that share their inputs with another row (0 = pass). With folds: number = test rows whose input twin sits in that
    fold's training rows (0 = pass). Also reported: duplicate clusters and how many have labels within tol_y eV
    (near-identical label rows)."""
    Xa = np.round(np.asarray(X, float), decimals) + 0.0  # -0.0 becomes 0.0: same value, other bytes
    codes = pd.factorize(pd.Series([r.tobytes() for r in Xa]))[0]
    counts = np.bincount(codes)
    dup = counts[codes] > 1
    ys = pd.Series(np.asarray(y, float)).groupby(codes)
    spread = (ys.max() - ys.min())[counts > 1]
    n_clusters, n_close = int((counts > 1).sum()), int((spread <= tol_y).sum())
    extra = {"dup_rows": int(dup.sum()), "dup_clusters": n_clusters, "clusters_labels_within_tol": n_close}
    if folds is None:
        n = int(dup.sum())
        return _result("Duplicates", "duplicate_labels", n == 0, n,
                       f"{n} rows share their inputs with another row ({n_clusters} clusters, {n_close} with labels "
                       f"within {tol_y} eV)", **extra)
    n, n_test = 0, 0
    for tr, te in _pairs(folds):
        tr_codes = set(codes[tr].tolist())
        n += int(sum(codes[i] in tr_codes for i in te))
        n_test += len(te)
    return _result("Duplicates", "duplicate_labels", n == 0, n,
                   f"{n} of {n_test} test rows have an input twin in training ({n_clusters} duplicate clusters, "
                   f"{n_close} with labels within {tol_y} eV)", **extra)


# --- Illegitimate inputs -------------------------------------------------------------------------------------------
def illegitimate_feature_scan(X: pd.DataFrame, y, known_outputs=(), r_max: float = 0.95) -> dict:
    """Flag input columns that are named outputs of the system being predicted (`known_outputs`: e.g. another DFT
    energy of the same surface, a relaxed structure) or that track the target too closely (|Pearson r| or
    |Spearman rho| > r_max on the rows given, our pick 0.95). number = flagged columns (0 = pass)."""
    y = pd.Series(np.asarray(y, float), index=X.index)
    named = [c for c in X.columns if c in set(known_outputs)]
    r = X.apply(lambda c: abs(c.corr(y)) if c.std() > 0 else 0.0)
    rho = X.apply(lambda c: abs(c.corr(y, method="spearman")) if c.std() > 0 else 0.0)
    close = [c for c in X.columns if max(r[c], rho[c]) > r_max]
    flagged = sorted(set(named) | set(close))
    top = r.idxmax()
    return _result("Illegitimate inputs", "illegitimate_feature_scan", not flagged, len(flagged),
                   f"flagged: {', '.join(flagged) if flagged else 'none'}; largest |r| {r[top]:.2f} ({top})",
                   flagged=flagged, max_abs_r=float(r[top]))


# --- Baselines -----------------------------------------------------------------------------------------------------
def baselines_present(scores: dict, model: str, required=("mean",)) -> dict:
    """`scores`: model name -> error (MAE) under the same split. The required baselines must be present and the model
    must beat each. number = model error / best baseline error (< 1 = beats them all)."""
    missing = [b for b in required if b not in scores]
    base = {k: v for k, v in scores.items() if k != model}
    if missing or model not in scores or not base:
        return _result("Baselines", "baselines_present", False, np.nan,
                       f"missing: {', '.join(missing) or model}")
    best = min(base, key=base.get)
    ratio = scores[model] / base[best]
    return _result("Baselines", "baselines_present", ratio < 1, ratio,
                   f"{len(base)} baselines; best baseline {best} {base[best]:.3f}, {model} {scores[model]:.3f}",
                   best_baseline=best)


# --- Uncertainty ---------------------------------------------------------------------------------------------------
def seed_spread(scores, min_seeds: int = 5) -> dict:
    """Errors of one model over several seeds (or folds). Pass when at least min_seeds were run (our pick 5).
    number = range (max - min) of the errors; mean, sd and n in the result."""
    s = np.asarray(scores, float)
    rng = float(np.ptp(s)) if len(s) else np.nan
    return _result("Uncertainty", "seed_spread", len(s) >= min_seeds, rng,
                   f"{len(s)} seeds: mean {s.mean():.3f}, sd {s.std(ddof=1) if len(s) > 1 else np.nan:.3f}, "
                   f"range {rng:.3f}", n=len(s), mean=float(s.mean()), sd=float(s.std(ddof=1)) if len(s) > 1 else np.nan)


def per_group_errors(y, yhat, groups, min_n: int = 5, ratio_max: float = 2.0) -> dict:
    """MAE per group (a row may belong to several, e.g. both elements of an alloy), groups with at least min_n rows.
    number = worst group MAE / overall MAE; pass when <= ratio_max (our pick 2). The table is in `table`."""
    e = np.abs(np.asarray(yhat, float) - np.asarray(y, float))
    g = _as_sets(groups)
    long = pd.DataFrame([(k, ei) for gi, ei in zip(g, e) for k in gi], columns=["group", "ae"])
    tab = long.groupby("group").ae.agg(MAE="mean", n="size").reset_index()
    tab = tab[tab.n >= min_n].sort_values("MAE", ascending=False, ignore_index=True)
    overall = float(e.mean())
    worst = tab.iloc[0] if len(tab) else None
    ratio = float(worst.MAE / overall) if worst is not None else np.nan
    return _result("Uncertainty", "per_group_errors", bool(ratio <= ratio_max), ratio,
                   f"overall MAE {overall:.3f}; worst group {worst.group} {worst.MAE:.3f} (n = {int(worst.n)}); "
                   f"{int((tab.MAE > ratio_max * overall).sum())} of {len(tab)} groups above {ratio_max} x overall",
                   table=tab)


# --- Label quality -------------------------------------------------------------------------------------------------
def label_noise_floor(mae: float, floor: float, floor_name: str = "label noise floor") -> dict:
    """An error below the noise of the labels says nothing more about reality than the labels do. Pass when the
    reported MAE is at or above the stated floor. number = MAE / floor."""
    ratio = mae / floor
    return _result("Label quality", "label_noise_floor", mae >= floor, ratio,
                   f"MAE {mae:.3f} eV = {ratio:.1f} x the {floor_name} ({floor:.3f} eV)")


# --- Controls ------------------------------------------------------------------------------------------------------
def y_randomisation(make_model: Callable, X, y, folds, n_shuffles: int = 3, seed: int = 0, margin: float = 0.9) -> dict:
    """Y-randomisation: refit with the training labels shuffled, score on the true test labels. The model must fail:
    pass when the shuffled MAE is at least margin x the MAE of predicting the training mean (our pick 0.9).
    number = MAE shuffled / MAE real."""
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    real, shuf, mean = [], [], []
    for tr, te in _pairs(folds):
        Xtr, Xte = _take(X, tr), _take(X, te)
        real.append(_mae(y[te], make_model().fit(Xtr, y[tr]).predict(Xte)))
        mean.append(_mae(y[te], np.full(len(te), y[tr].mean())))
        for _ in range(n_shuffles):
            shuf.append(_mae(y[te], make_model().fit(Xtr, rng.permutation(y[tr])).predict(Xte)))
    r, s, m = float(np.mean(real)), float(np.mean(shuf)), float(np.mean(mean))
    return _result("Controls", "y_randomisation", s >= margin * m and r < s, s / r if r > 0 else np.nan,
                   f"MAE real {r:.3f}, shuffled labels {s:.3f}, training mean {m:.3f}",
                   mae_real=r, mae_shuffled=s, mae_mean=m)


def random_feature_floor(make_model: Callable, X: pd.DataFrame, y, folds, columns, n_random: int = 5,
                         n_repeats: int = 5, seed: int = 0) -> dict:
    """Random pseudo-features as an importance floor (`williams_2019_enabling`): add n_random columns of Gaussian noise,
    fit `make_model(columns + random columns)` in each fold, and measure permutation importance (rise of the test MAE
    when one column is shuffled, mean over repeats and folds). Real features at or below the best random column carry
    no usable signal. number = real features above the floor; pass when at least one is (and the table is in
    `table`)."""
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    cols = list(columns)
    rnd = [f"random_{i}" for i in range(n_random)]
    Xr = X[cols].copy()
    for c in rnd:
        Xr[c] = rng.normal(size=len(Xr))
    allc = cols + rnd
    imp = np.zeros(len(allc))
    pairs = _pairs(folds)
    for tr, te in pairs:
        m = make_model(allc).fit(Xr.iloc[tr], y[tr])
        Xte = Xr.iloc[te].copy()
        base = _mae(y[te], m.predict(Xte))
        for j, c in enumerate(allc):
            keep = Xte[c].to_numpy().copy()
            rise = 0.0
            for _ in range(n_repeats):
                Xte[c] = rng.permutation(keep)
                rise += _mae(y[te], m.predict(Xte)) - base
            Xte[c] = keep
            imp[j] += rise / n_repeats / len(pairs)
    tab = pd.DataFrame({"feature": allc, "importance": imp, "random": [c in rnd for c in allc]})
    tab = tab.sort_values("importance", ascending=False, ignore_index=True)
    floor = float(tab[tab.random].importance.max())
    above = int(((~tab.random) & (tab.importance > floor)).sum())
    return _result("Controls", "random_feature_floor", above > 0, above,
                   f"{above} of {len(cols)} features above the best of {n_random} random columns "
                   f"(floor {floor:.4f} eV)", floor=floor, table=tab)
