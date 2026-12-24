"""DA1-specific helpers for the pitfall demonstrations (leakage, near-duplicates, label noise) on DA1.

The generic checks live in `hydrogen_ml.checklist`; this module only builds the DA1 tables and splits the demonstrations
need, on top of `hydrogen_ml.da1` (raw file) and `hydrogen_ml.da1_bench` (features, models, folds).

- `site_rows`: one row per adsorption site (several per slab), with the surface's composition features. The sites of
  one slab are the near-duplicates of DA1 (`back_2019_design`, `li_2024_md`).
- `site_folds`: k-fold over site rows at random, or with all sites of one surface in the same fold.
- `site_twins`, `twin_in_training`: sites of one slab that relaxed to the same minimum (energies within 0.01 eV), and
  whether a test site's twin is in training.
- `pair_mate_differences`: how far apart the labels of AB, A3B and AB3 of one pair are, against random alloy pairs
  (why grouping by element pair changes little on DA1).
- `all_surface_folds`, `pure_interp_feature`: the pure-metal-label feature, leaky (computed from all labels while the
  pure metals sit in the test folds) or clean (from the training fold only) (`tran_2020_methods`).
- `nn_distance`: distance of each test surface to its nearest training surface in standardized feature space
  (`sheridan_2013_time`).
- `top_k_window`: the k design surfaces predicted closest to the centre of the optimum window, and how many of them
  are training labels (`merchant_2023_scaling`, `chen_2022_universal`).
- `DFT_EXPERIMENT_GAP`: published DFT-vs-experiment errors of adsorption energies (tables and pages of the papers).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import da1 as D1
from . import da1_bench as B
from .da1_labels import KCAL_TO_EV

KJ_TO_EV = 1 / 96.485  # 1 kJ/mol in eV

# DFT against experiment, adsorption energies on transition-metal surfaces. Values as printed in the papers.
DFT_EXPERIMENT_GAP = [
    {"source": "wellendorff_2015_benchmark", "functional": "BEEF-vdW", "what": "chemisorption, weighted MAE",
     "value": 16.0, "unit": "kJ/mol", "where": "Table 4a, p. 13"},
    {"source": "wellendorff_2015_benchmark", "functional": "RPBE", "what": "chemisorption, weighted MAE",
     "value": 17.7, "unit": "kJ/mol", "where": "Table 4a, p. 13"},
    {"source": "wellendorff_2015_benchmark", "functional": "PBE", "what": "chemisorption, weighted MAE",
     "value": 23.1, "unit": "kJ/mol", "where": "Table 4a, p. 13"},
    {"source": "araujo_2022_adsorption", "functional": "BEEF-vdW", "what": "CE39, chemisorption, MAE",
     "value": 4.4, "unit": "kcal/mol", "where": "Table 1, p. 4"},
    {"source": "araujo_2022_adsorption", "functional": "RPBE", "what": "CE39, chemisorption, MAE",
     "value": 5.3, "unit": "kcal/mol", "where": "Table 1, p. 4"},
    {"source": "araujo_2022_adsorption", "functional": "PBE", "what": "CE39, chemisorption, MAE",
     "value": 9.0, "unit": "kcal/mol", "where": "Table 1, p. 4"},
    {"source": "araujo_2022_adsorption", "functional": "PBE+D3", "what": "CE39, chemisorption, MAE",
     "value": 13.9, "unit": "kcal/mol", "where": "Table 1, p. 4"},
]


def dft_experiment_gap() -> pd.DataFrame:
    """DFT_EXPERIMENT_GAP as a table with the values converted to eV."""
    t = pd.DataFrame(DFT_EXPERIMENT_GAP)
    t["eV"] = t.value * t.unit.map({"kJ/mol": KJ_TO_EV, "kcal/mol": KCAL_TO_EV})
    return t


# --- sites ---------------------------------------------------------------------------------------------------------
def site_rows(rt: pd.DataFrame, checks: pd.DataFrame, ads: str, drop_flagged: bool = True) -> pd.DataFrame:
    """One row per single-adsorbate site of `ads` from `da1.reaction_table`, merged with the geometry
    checks of `da1_labels` (geometry_checks.csv: surface, ads, site_n, flagged). Flagged sites are dropped by default (as for E_min_kept).
    Columns: surface, site_n, y (site energy), stype, pair, elements, is_pure, n_sites (of the surface) and the
    composition features of `da1_bench` (the same for every site of a surface)."""
    m = rt["product"].str.extract(r"^(H|N|NH)\*(?:_(\d+))?$")
    s = rt.assign(ads=m[0], site_n=m[1].fillna("0")).dropna(subset=["ads"])
    s = s[s.ads == ads].assign(site_n=lambda d: d.site_n.astype(int))
    s = s.merge(checks[["surface", "ads", "site_n", "flagged"]], on=["surface", "ads", "site_n"], how="left")
    if s.flagged.isna().any():
        raise ValueError(f"{int(s.flagged.isna().sum())} sites without a geometry check")
    if drop_flagged:
        s = s[~s.flagged.astype(bool)]
    info = pd.DataFrame([D1.surface_info(x) for x in s.surface.unique()]).set_index("surface")
    t = pd.DataFrame({"surface": s.surface.to_numpy(), "site_n": s.site_n.to_numpy(), "y": s.E.to_numpy(float)})
    t["stype"] = t.surface.map(info.stype)
    t["pair"] = t.surface.map(info.pair)
    t["elements"] = t.surface.map(lambda x: tuple(sorted(e for e, _ in D1.parse_composition(x))))
    t["is_pure"] = t.stype == "A1"
    t["n_sites"] = t.groupby("surface").y.transform("size")
    f = B.features(t.surface)
    t = pd.concat([t.reset_index(drop=True), f.reset_index(drop=True)], axis=1)
    return t.sort_values(["surface", "site_n"], ignore_index=True)


def site_twins(S: pd.DataFrame, tol: float = 0.01) -> np.ndarray:
    """Twin cluster of each site row: sites of the same surface whose energies chain within tol eV (sites that relaxed
    to the same minimum, as in `da1.near_duplicate_sites`) share a cluster id. Returns one id per row (row order)."""
    o = S.sort_values(["surface", "y"])
    new = (o.surface != o.surface.shift()) | (o.y.diff() >= tol)
    ids = pd.Series(np.cumsum(new.to_numpy()), index=o.index)
    return ids.loc[S.index].to_numpy()


def twin_in_training(twins: np.ndarray, folds) -> np.ndarray:
    """For each row (as a test row of its fold), whether another row of its twin cluster is in that fold's
    training rows."""
    out = np.zeros(len(twins), bool)
    for f in folds:
        seen = set(twins[f.train].tolist())
        out[f.test] = [t in seen for t in twins[f.test]]
    return out


def site_folds(S: pd.DataFrame, k: int = 5, seed: int = 0, by: str | None = None) -> list[B.Fold]:
    """k-fold over all site rows. by=None: rows assigned at random; by='surface' (or any column): every row of one
    value of that column in the same fold, values assigned at random."""
    rng = np.random.default_rng(seed)
    if by is None:
        f = np.empty(len(S), int)
        f[rng.permutation(len(S))] = np.arange(len(S)) % k
        name = "random (site rows)"
    else:
        codes, uniq = pd.factorize(S[by])
        g = np.empty(len(uniq), int)
        g[rng.permutation(len(uniq))] = np.arange(len(uniq)) % k
        f = g[codes]
        name = f"grouped ({by})"
    idx = np.arange(len(S))
    return [B.Fold(name, str(i), idx[f != i], idx[f == i]) for i in range(k)]


# --- element pairs -------------------------------------------------------------------------------------------------
def pair_mate_differences(T: pd.DataFrame, n_random: int = 20000, seed: int = 0) -> dict:
    """|label difference| between pair-mates (two alloys of the same element pair: AB vs A3B, AB vs AB3, A3B vs AB3)
    and between random alloy pairs of different element pairs (n_random draws). Returns medians, means and counts."""
    a = T[~T.is_pure.astype(bool)]
    mates = []
    for _, g in a.groupby("pair"):
        y = g.y.to_numpy(float)
        mates += [abs(y[i] - y[j]) for i in range(len(y)) for j in range(i + 1, len(y))]
    rng = np.random.default_rng(seed)
    y, p = a.y.to_numpy(float), a.pair.to_numpy()
    i, j = rng.integers(0, len(a), n_random), rng.integers(0, len(a), n_random)
    ok = p[i] != p[j]
    rand = np.abs(y[i[ok]] - y[j[ok]])
    mates = np.asarray(mates)
    return {"median_mates": float(np.median(mates)), "median_random": float(np.median(rand)),
            "mean_mates": float(mates.mean()), "mean_random": float(rand.mean()),
            "n_mate_pairs": int(len(mates)), "n_random_pairs": int(len(rand)),
            "label_sd": float(a.y.std())}


def elements_seen_in_training(T: pd.DataFrame, folds) -> dict:
    """For each fold, how many elements of the test alloys are absent from its training pool; and the share of test
    alloys whose two elements are both in training."""
    els = list(T.elements)
    missing, both, n = 0, 0, 0
    for f in folds:
        seen = set().union(*[set(els[i]) for i in f.train])
        test_el = set().union(*[set(els[i]) for i in f.test])
        missing += len(test_el - seen)
        both += sum(set(els[i]) <= seen for i in f.test)
        n += len(f.test)
    return {"test_elements_unseen": missing, "share_test_both_elements_seen": both / n if n else np.nan}


# --- pure-metal labels as a feature --------------------------------------------------------------------------------
def all_surface_folds(T: pd.DataFrame, k: int = 5, seed: int = 0) -> list[B.Fold]:
    """k-fold over every surface at random, pure metals included in the test folds (unlike `da1_bench.random_folds`)."""
    rng = np.random.default_rng(seed)
    f = np.empty(len(T), int)
    f[rng.permutation(len(T))] = np.arange(len(T)) % k
    idx = np.arange(len(T))
    return [B.Fold("random (all surfaces)", str(i), idx[f != i], idx[f == i]) for i in range(k)]


def pure_interp_feature(T: pd.DataFrame, rows) -> np.ndarray:
    """Composition-weighted pure-metal labels, sum over elements of x_e E(e12), with the pure-metal labels taken from
    the surfaces at positions `rows` only (`da1_bench.CompositionInterpolation`: an absent pure metal falls back to
    the element average, then to the mean of those rows). rows = all surfaces: the leaky version."""
    rows = np.asarray(rows, int)
    m = B.CompositionInterpolation().fit(T.iloc[rows], T.y.to_numpy(float)[rows])
    return m.predict(T)


# --- distance to training ------------------------------------------------------------------------------------------
def nn_distance(T: pd.DataFrame, folds, cols=None) -> np.ndarray:
    """For every test surface of every fold, the Euclidean distance to its nearest training surface on the
    standardized features (scaler fitted on the fold's training rows). Concatenated over folds."""
    cols = list(cols or B.FEATURES)
    X = T[cols].to_numpy(float)
    out = []
    for f in folds:
        sc = StandardScaler().fit(X[f.train])
        nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(X[f.train]))
        out.append(nn.kneighbors(sc.transform(X[f.test]))[0][:, 0])
    return np.concatenate(out) if out else np.array([])


# --- top-k "discoveries" -------------------------------------------------------------------------------------------
def top_k_window(surfaces, pred, labelled, k: int = 20, window=B.OPTIMUM_WINDOW) -> pd.DataFrame:
    """The k surfaces whose prediction is closest to the centre of the window, with whether each was a training
    label (`labelled`: a set of surface names)."""
    c = 0.5 * (window[0] + window[1])
    t = pd.DataFrame({"surface": list(surfaces), "pred": np.asarray(pred, float)})
    t["dist_centre"] = (t.pred - c).abs()
    t["labelled"] = t.surface.isin(set(labelled))
    return t.sort_values(["dist_centre", "surface"], ignore_index=True).head(k)
