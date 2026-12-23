"""DA1 main benchmark: how much does a model's error grow when the test alloys are kept out of
training by family instead of at random?

Uses the labels of `hydrogen_ml.da1_labels` (file data/processed/DA1/labels/lowest_sites_flags.csv): one row per
adsorbate x surface, main target E_min_kept (lowest site after dropping sites whose metal slab moved > 0.5 Angstrom),
E_min (lowest site, all sites) as a sensitivity check.

1. Features from the surface name only (`features`): composition-weighted mean, minimum and spread (max - min) of six
   elemental properties over the 12 metal atoms, the minority-element fraction and the structure type (one-hot).
   No DFT result of any system enters the features (`back_2019_convolutional`, `tran_2020_methods`).
2. Model ladder, the same folds for all (`model_ladder`): mean, 1-NN, element average, composition interpolation of
   pure-metal labels (`jacobsen_2001_catalyst`), ridge, random forest, gradient boosting; for E_NH also the linear
   scaling from E_N of the same surface (`medford_2015_sabatier`), which does use a DFT result of the test surface
   and is therefore a physics reference, not a composition model.
3. Splits on surfaces (`random_folds`, `pair_folds`, `loeo_folds`, `loco_folds`, `value_range_fold`): random; grouped
   by unordered element pair (AB, A3B and AB3 together); leave one element out; LOCO-CV on k-means clusters, k = 2 to
   10 (`meredig_2018_machine`, `durdy_2022_random`); value-range hold-out of the top and bottom 5 % binders
   (`segal_2025_known`).
   Pure metals (A1) are never test surfaces and are always in training: the composition
   interpolation needs them. Exception, leave one element out: the pure metal of the held-out element is removed
   from training too, so that element is truly unseen (our pick).
4. Equal training size across splits (`omee_2024_structure`): every training set is all pure metals of the pool plus
   the same number of alloy surfaces drawn at random from the pool (`subsample_train`). A LOCO fold whose pool is
   smaller keeps its whole pool and is flagged (`short_train`).
5. Metrics (`metrics`): MAE, RMSE, bias, max error, parity slope; precision and recall of "inside the optimum window"
   for E_N (`window_pr`); cluster-bootstrap interval of a ratio of MAEs (`ratio_bootstrap`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import da1 as D1

# --- elemental properties --------------------------------------------------------------------------------------
# Z, group (IUPAC 1-18) and period are exact. chi: Pauling electronegativity as tabulated in the CRC Handbook of
# Chemistry and Physics (values of Allred 1961, J. Inorg. Nucl. Chem. 17, 215); for Sn, Tl and Pb, which have one value
# per oxidation state, the single value of the usual periodic table is used (Sn 1.96, Tl 1.62, Pb 2.33).
# n_d: d electrons of the free atom in its ground-state configuration (NIST Atomic Spectra Database), e.g. Cr 3d5 4s1,
# Pd 4d10, Pt 5d9 6s1, Al 0, filled d shell = 10 for Zn to Bi. Atomic and metallic radii are left out: we did not
# have one source we trust for all 37 metals.
ELEMENTS = {  # symbol: (Z, group, period, chi, n_d)
    "Al": (13, 13, 3, 1.61, 0),
    "Sc": (21, 3, 4, 1.36, 1), "Ti": (22, 4, 4, 1.54, 2), "V": (23, 5, 4, 1.63, 3), "Cr": (24, 6, 4, 1.66, 5),
    "Mn": (25, 7, 4, 1.55, 5), "Fe": (26, 8, 4, 1.83, 6), "Co": (27, 9, 4, 1.88, 7), "Ni": (28, 10, 4, 1.91, 8),
    "Cu": (29, 11, 4, 1.90, 10), "Zn": (30, 12, 4, 1.65, 10), "Ga": (31, 13, 4, 1.81, 10),
    "Y": (39, 3, 5, 1.22, 1), "Zr": (40, 4, 5, 1.33, 2), "Nb": (41, 5, 5, 1.60, 4), "Mo": (42, 6, 5, 2.16, 5),
    "Tc": (43, 7, 5, 1.90, 5), "Ru": (44, 8, 5, 2.20, 7), "Rh": (45, 9, 5, 2.28, 8), "Pd": (46, 10, 5, 2.20, 10),
    "Ag": (47, 11, 5, 1.93, 10), "Cd": (48, 12, 5, 1.69, 10), "In": (49, 13, 5, 1.78, 10), "Sn": (50, 14, 5, 1.96, 10),
    "La": (57, 3, 6, 1.10, 1), "Hf": (72, 4, 6, 1.30, 2), "Ta": (73, 5, 6, 1.50, 3), "W": (74, 6, 6, 2.36, 4),
    "Re": (75, 7, 6, 1.90, 5), "Os": (76, 8, 6, 2.20, 6), "Ir": (77, 9, 6, 2.20, 7), "Pt": (78, 10, 6, 2.28, 9),
    "Au": (79, 11, 6, 2.54, 10), "Hg": (80, 12, 6, 2.00, 10), "Tl": (81, 13, 6, 1.62, 10), "Pb": (82, 14, 6, 2.33, 10),
    "Bi": (83, 15, 6, 2.02, 10),
}
PROPS = ("Z", "group", "period", "chi", "n_d", "n_val")


def element_props(el: str) -> dict:
    """The six properties of one element. n_val (valence electrons) = group for groups 3-12, group - 10 for the
    p-block metals (Al, Ga, In, Tl 3; Sn, Pb 4; Bi 5) (our pick of convention)."""
    z, g, p, chi, nd = ELEMENTS[el]
    return {"Z": z, "group": g, "period": p, "chi": chi, "n_d": nd, "n_val": g if g <= 12 else g - 10}


STYPES = ("A1", "L1_0", "L1_2")
OPTIMUM_WINDOW = (-1.0, 0.0)  # eV, E_N within -0.50 +/- 0.5 eV of the volcano peak (da1_labels.n_reference)
DFT_FLOOR = 0.07  # eV, MAE with which CatBench reproduced the Mamun labels (Moon et al. 2025)


def surface_features(surface: str) -> dict:
    """Features of one surface, from its name only: for each property the composition-weighted mean over the 12
    atoms, the minimum and the spread (max - min, 0 for a pure metal); minority fraction (0, 0.25 or 0.5);
    structure type one-hot."""
    comp = D1.parse_composition(surface)
    w = np.array([n for _, n in comp], float) / 12.0
    vals = [element_props(e) for e, _ in comp]
    out = {}
    for p in PROPS:
        v = np.array([d[p] for d in vals], float)
        out[f"mean_{p}"] = float(w @ v)
        out[f"min_{p}"] = float(v.min())
        out[f"spread_{p}"] = float(v.max() - v.min())
    out["x_minority"] = float(w.min()) if len(w) > 1 else 0.0
    st = D1.structure_type(comp)
    for s in STYPES:
        out[f"is_{s}"] = float(st == s)
    return out


def features(surfaces) -> pd.DataFrame:
    """Feature table, one row per surface name (index = surface). Each row depends on its own name only."""
    surfaces = list(surfaces)
    return pd.DataFrame([surface_features(s) for s in surfaces], index=pd.Index(surfaces, name="surface"))


FEATURES = list(features(["Pt12"]).columns)
CLUSTER_FEATURES = [c for c in FEATURES if not c.startswith("is_") and c != "x_minority"]  # chemistry only (our pick)


def target_table(labels: pd.DataFrame, ads: str, column: str = "E_min_kept") -> pd.DataFrame:
    """One row per surface with a label for `ads`: surface, y, stype, pair, elements (tuple), is_pure, the features,
    and E_N (E_N's E_min_kept, else its E_min, else NaN) for the scaling baseline of NH."""
    b = labels[labels.ads == ads].dropna(subset=[column])
    t = pd.DataFrame({"surface": b.surface.to_numpy(), "y": b[column].to_numpy(float),
                      "stype": b.stype.to_numpy(), "pair": b.pair.to_numpy()})
    t["elements"] = t.surface.map(lambda s: tuple(sorted(e for e, _ in D1.parse_composition(s))))
    t["is_pure"] = t.stype == "A1"
    n = labels[labels.ads == "N"].set_index("surface")
    en = n.E_min_kept.fillna(n.E_min) if len(n) else pd.Series(dtype=float)
    t["E_N"] = t.surface.map(en).astype(float)
    f = features(t.surface)
    t = pd.concat([t.reset_index(drop=True), f.reset_index(drop=True)], axis=1)
    return t.sort_values("surface", ignore_index=True)


# --- models ------------------------------------------------------------------------------------------------------
class MeanModel:
    def fit(self, T, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, T):
        return np.full(len(T), self.m)


class FeatureModel:
    """A scikit-learn regressor on the feature columns."""

    def __init__(self, est, cols=None):
        self.est, self.cols = est, list(cols or FEATURES)

    def fit(self, T, y):
        self.est.fit(T[self.cols].to_numpy(float), y)
        return self

    def predict(self, T):
        return self.est.predict(T[self.cols].to_numpy(float))


class ElementAverage:
    """Additive baseline: each element gets the mean label of the training surfaces that contain it; a surface gets
    the plain average over its distinct elements. An element absent from training gets the training mean."""

    def fit(self, T, y):
        y = np.asarray(y, float)
        self.m = float(y.mean())
        rows = [(e, v) for els, v in zip(T.elements, y) for e in els]
        self.val = pd.DataFrame(rows, columns=["el", "y"]).groupby("el").y.mean().to_dict()
        return self

    def predict(self, T):
        return np.array([np.mean([self.val.get(e, self.m) for e in els]) for els in T.elements])


class CompositionInterpolation:
    """E = x_A E_A + x_B E_B with E_A, E_B the labels of the pure metals in training. A missing pure value (Ni12 has no
    label; the held-out element under leave one element out) falls back to the element average, then to the mean."""

    def fit(self, T, y):
        y = np.asarray(y, float)
        self.ea = ElementAverage().fit(T, y)
        pure = np.asarray(T.is_pure, bool)
        self.pure = {T.elements.iloc[i][0]: y[i] for i in np.where(pure)[0]}
        return self

    def _value(self, e):
        return self.pure.get(e, self.ea.val.get(e, self.ea.m))

    def predict(self, T):
        return np.array([sum(n / 12.0 * self._value(e) for e, n in D1.parse_composition(s)) for s in T.surface])


class NScaling:
    """Linear scaling E_NH = a + b E_N on the same surface, fitted on the training rows that have E_N. Uses the DFT E_N
    of the test surface: a physics reference, not a composition model. No E_N: training mean."""

    def fit(self, T, y):
        y = np.asarray(y, float)
        x = T.E_N.to_numpy(float)
        ok = np.isfinite(x)
        self.m = float(y.mean())
        self.b, self.a = np.polyfit(x[ok], y[ok], 1) if ok.sum() >= 2 else (0.0, self.m)
        return self

    def predict(self, T):
        x = T.E_N.to_numpy(float)
        return np.where(np.isfinite(x), self.a + self.b * np.nan_to_num(x), self.m)


# Fixed hyperparameters, no inner tuning for the trees (our pick: sane defaults sized for the 10-fold-slower author's
# PC); ridge chooses its penalty by efficient leave-one-out CV inside the training set (RidgeCV), which is nested.
RF_PARAMS = dict(n_estimators=100, min_samples_leaf=2, max_features=0.5, n_jobs=1)
GBM_PARAMS = dict(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.0,
                  early_stopping=False)
RIDGE_ALPHAS = np.logspace(-3, 3, 13)

MODEL_ORDER = ["mean", "1-NN", "element avg.", "comp. interp.", "ridge", "random forest", "gradient boosting",
               "N scaling"]


def model_ladder(with_scaling: bool = False) -> dict:
    """Name -> factory(seed) for the model ladder, in MODEL_ORDER."""
    m = {
        "mean": lambda s: MeanModel(),
        "1-NN": lambda s: FeatureModel(make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=1))),
        "element avg.": lambda s: ElementAverage(),
        "comp. interp.": lambda s: CompositionInterpolation(),
        "ridge": lambda s: FeatureModel(make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))),
        "random forest": lambda s: FeatureModel(RandomForestRegressor(random_state=s, **RF_PARAMS)),
        "gradient boosting": lambda s: FeatureModel(HistGradientBoostingRegressor(random_state=s, **GBM_PARAMS)),
    }
    if with_scaling:
        m["N scaling"] = lambda s: NScaling()
    return m


# --- splits ------------------------------------------------------------------------------------------------------
@dataclass
class Fold:
    split: str
    fold: str
    train: np.ndarray  # positions in the target table: the training pool (before subsampling)
    test: np.ndarray
    meta: dict = field(default_factory=dict)


def _alloys(T) -> np.ndarray:
    return np.where(~np.asarray(T.is_pure, bool))[0]


def _pure(T) -> np.ndarray:
    return np.where(np.asarray(T.is_pure, bool))[0]


def _folds_from_labels(T, fold_of_alloy: np.ndarray, split: str, k: int, meta=None) -> list[Fold]:
    alloys, pure = _alloys(T), _pure(T)
    out = []
    for f in range(k):
        te = alloys[fold_of_alloy == f]
        tr = np.sort(np.r_[pure, alloys[fold_of_alloy != f]])
        out.append(Fold(split, str(f), tr, te, dict(meta or {})))
    return out


def random_folds(T, k: int = 5, seed: int = 0) -> list[Fold]:
    """k-fold over the alloy surfaces at random; pure metals in every training pool."""
    alloys = _alloys(T)
    rng = np.random.default_rng(seed)
    f = np.empty(len(alloys), int)
    f[rng.permutation(len(alloys))] = np.arange(len(alloys)) % k
    return _folds_from_labels(T, f, "random", k)


def pair_folds(T, k: int = 5, seed: int = 0) -> list[Fold]:
    """k-fold over unordered element pairs: AB, A3B and AB3 of one pair always fall in the same fold."""
    alloys = _alloys(T)
    pairs = T.pair.to_numpy()[alloys]
    uniq = np.unique(pairs)
    rng = np.random.default_rng(seed)
    perm = uniq[rng.permutation(len(uniq))]
    g = {p: i % k for i, p in enumerate(perm)}
    return _folds_from_labels(T, np.array([g[p] for p in pairs]), "grouped (pair)", k)


def loeo_folds(T, elements=None, min_test: int = 10) -> list[Fold]:
    """Leave one element out: test = alloys that contain the element; training pool = surfaces without it (its pure
    metal is in neither). Elements with fewer than min_test test alloys are skipped (our pick)."""
    has = {e: np.array([e in els for els in T.elements]) for e in sorted({e for els in T.elements for e in els})}
    elements = sorted(has) if elements is None else [e for e in elements if e in has]
    pure = np.asarray(T.is_pure, bool)
    out = []
    for e in elements:
        te = np.where(has[e] & ~pure)[0]
        if len(te) < min_test:
            continue
        out.append(Fold("leave one element out", e, np.where(~has[e])[0], te, {"element": e}))
    return out


def loco_folds(T, ks=range(2, 11), seed: int = 0, cols=None) -> list[Fold]:
    """LOCO-CV: k-means (k = 2 to 10) on the standardized chemistry features of the alloys; each cluster held out once,
    pure metals always in training."""
    cols = list(cols or CLUSTER_FEATURES)
    alloys = _alloys(T)
    X = StandardScaler().fit_transform(T[cols].to_numpy(float)[alloys])
    out = []
    for k in ks:
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        for f in _folds_from_labels(T, lab, "LOCO (k-means)", k, {"k": k}):
            f.fold = f"k{k}c{f.fold}"
            out.append(f)
    return out


def value_range_fold(T, q: float = 0.05) -> list[Fold]:
    """Test = the alloys below the q quantile or above the 1 - q quantile of the alloy labels."""
    alloys = _alloys(T)
    y = T.y.to_numpy(float)[alloys]
    lo, hi = np.quantile(y, [q, 1 - q])
    ext = (y <= lo) | (y >= hi)
    tr = np.sort(np.r_[_pure(T), alloys[~ext]])
    return [Fold("value range", "tails", tr, alloys[ext], {"lo": float(lo), "hi": float(hi)})]


SPLIT_ORDER = ["random", "grouped (pair)", "leave one element out", "LOCO (k-means)", "value range"]


def subsample_train(T, pool: np.ndarray, n_alloy: int, rng) -> tuple[np.ndarray, bool]:
    """All pure metals of the pool plus n_alloy alloys drawn from it at random. Returns (positions, short) where short
    means the pool had fewer than n_alloy alloys (all are then used)."""
    pure = np.asarray(T.is_pure, bool)[pool]
    p, a = pool[pure], pool[~pure]
    short = len(a) < n_alloy
    a = a if short else rng.choice(a, n_alloy, replace=False)
    return np.sort(np.r_[p, a]), bool(short)


def common_alloy_size(T, share: float = 0.6) -> int:
    """Alloy training size shared by every split: 60 % of the labelled alloys (our pick); every random, grouped,
    leave-one-element-out and value-range pool holds at least 80 % of them."""
    return int(share * len(_alloys(T)))


# --- metrics -----------------------------------------------------------------------------------------------------
def metrics(y, yhat) -> dict:
    """MAE, RMSE, bias (mean of prediction - label), max absolute error, parity slope (least-squares slope of
    prediction on label; 1 = no shrinkage), n."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    slope = float(np.polyfit(y, yhat, 1)[0]) if len(y) > 1 and np.ptp(y) > 0 else np.nan
    return {"n": len(y), "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean()), "max_err": float(np.abs(e).max()), "slope": slope}


def window_pr(y, yhat, window=OPTIMUM_WINDOW) -> dict:
    """Precision and recall of 'inside the window' (bounds included): precision = right among predicted inside,
    recall = found among truly inside (NaN when undefined)."""
    lo, hi = window
    t = (np.asarray(y) >= lo) & (np.asarray(y) <= hi)
    p = (np.asarray(yhat) >= lo) & (np.asarray(yhat) <= hi)
    tp = int((t & p).sum())
    return {"n_true": int(t.sum()), "n_pred": int(p.sum()), "tp": tp,
            "precision": tp / p.sum() if p.sum() else np.nan, "recall": tp / t.sum() if t.sum() else np.nan}


def ratio_bootstrap(err_num, err_den, groups, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """MAE(num) / MAE(den) on the same surfaces, with a percentile interval from a cluster bootstrap that resamples
    groups (element pairs) with replacement (our pick: surfaces of one pair are not independent)."""
    a, b = np.abs(np.asarray(err_num, float)), np.abs(np.asarray(err_den, float))
    codes, uniq = pd.factorize(np.asarray(groups))
    sa = np.bincount(codes, a, len(uniq))
    sb = np.bincount(codes, b, len(uniq))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    r = sa[idx].sum(1) / sb[idx].sum(1)
    al = (1 - level) / 2
    return {"ratio": float(a.sum() / b.sum()), "lo": float(np.quantile(r, al)), "hi": float(np.quantile(r, 1 - al))}


# --- running -----------------------------------------------------------------------------------------------------
def run_folds(T, folds, models: dict, n_alloy: int, seed: int, keep_pred: bool = False):
    """Fit every model on every fold (training pool subsampled to the common size with this seed) and score it.
    Returns (one row per fold x model, predictions or None)."""
    y = T.y.to_numpy(float)
    rng = np.random.default_rng(10_000 + seed)
    rows, preds = [], []
    for f in folds:
        tr, short = subsample_train(T, f.train, n_alloy, rng)
        Ttr, Tte = T.iloc[tr], T.iloc[f.test]
        for name, make in models.items():
            p = make(seed).fit(Ttr, y[tr]).predict(Tte)
            rows.append({"split": f.split, "fold": f.fold, "seed": seed, "model": name, "n_train": len(tr),
                         "n_train_alloys": int((~Ttr.is_pure).sum()), "short_train": short, **f.meta,
                         **metrics(y[f.test], p)})
            if keep_pred:
                preds.append(pd.DataFrame({"split": f.split, "fold": f.fold, "seed": seed, "model": name,
                                           "surface": Tte.surface.to_numpy(), "pair": Tte.pair.to_numpy(),
                                           "y": y[f.test], "yhat": p}))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if keep_pred else None)


def fold_summary(fm: pd.DataFrame) -> pd.DataFrame:
    """Median and interquartile range of the fold MAEs, per split x model (all folds and seeds pooled)."""
    g = fm.groupby(["split", "model"]).MAE
    s = pd.DataFrame({"MAE_median": g.median(), "MAE_q25": g.quantile(0.25), "MAE_q75": g.quantile(0.75),
                      "MAE_mean": g.mean(), "folds": g.size()}).reset_index()
    s["split"] = pd.Categorical(s.split, [x for x in SPLIT_ORDER if x in set(s.split)], ordered=True)
    s["model"] = pd.Categorical(s.model, [x for x in MODEL_ORDER if x in set(s.model)], ordered=True)
    return s.sort_values(["split", "model"], ignore_index=True)


def pooled_errors(pred: pd.DataFrame) -> pd.DataFrame:
    """Per (target x) split x model x surface: label, mean prediction over seeds and mean absolute error over seeds (every alloy
    is tested once per seed in a k-fold split)."""
    p = pred.assign(ae=(pred.yhat - pred.y).abs())
    keys = (["target"] if "target" in p.columns else []) + ["split", "model", "surface", "pair"]
    return p.groupby(keys, as_index=False).agg(y=("y", "first"), yhat=("yhat", "mean"), ae=("ae", "mean"))


def relative_to_mean(fm: pd.DataFrame, reference: str = "random") -> pd.DataFrame:
    """Median fold MAE of each model divided by that of the mean model on the same split, next to the plain ratio.

    A hard split can also hold a harder test set: the mean model shows by how much. fm: fold metrics (target, split,
    model, MAE). Columns: MAE, vs_mean (MAE / MAE of the mean model), ratio (MAE / MAE on `reference`) and
    ratio_vs_mean (vs_mean / vs_mean on `reference`)."""
    m = fm.groupby(["target", "split", "model"]).MAE.median().rename("MAE").reset_index()
    base = m[m.model == "mean"].set_index(["target", "split"]).MAE
    m["vs_mean"] = m.MAE.to_numpy() / base.loc[list(zip(m.target, m.split))].to_numpy()
    ref = m[m.split == reference].set_index(["target", "model"])
    key = list(zip(m.target, m.model))
    m["ratio"] = m.MAE.to_numpy() / ref.MAE.loc[key].to_numpy()
    m["ratio_vs_mean"] = m.vs_mean.to_numpy() / ref.vs_mean.loc[key].to_numpy()
    return m


def ratio_by_seed(fm: pd.DataFrame, split: str = "grouped (pair)", reference: str = "random") -> pd.DataFrame:
    """MAE(split) / MAE(reference) for each target, model and seed (mean over the folds of a seed, weighted by the
    test size): how much the ratio moves with the draw of the splits."""
    d = fm[fm.split.isin([split, reference])]
    w = d.assign(abs_sum=d.MAE * d.n).groupby(["target", "model", "seed", "split"])[["abs_sum", "n"]].sum()
    mae = (w.abs_sum / w.n).unstack("split")
    r = (mae[split] / mae[reference]).rename("ratio").reset_index()
    return r.groupby(["target", "model"]).ratio.agg(["mean", "std", "min", "max", "size"]).reset_index()


def per_element_error(errors: pd.DataFrame, elements=None) -> pd.DataFrame:
    """MAE over the test alloys that contain each element, per split x model (from pooled_errors or LOEO rows)."""
    els = errors.surface.map(lambda s: [e for e, _ in D1.parse_composition(s)])
    long = errors.assign(element=els).explode("element")
    if elements is not None:
        long = long[long.element.isin(elements)]
    return long.groupby(["split", "model", "element"], as_index=False).agg(MAE=("ae", "mean"), n=("ae", "size"))
