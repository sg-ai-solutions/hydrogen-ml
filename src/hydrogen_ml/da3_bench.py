"""DA3 benchmark: the DA1 benchmark repeated on OC20 *H, *N and *NH, grouped by bulk.

Uses the per-slab labels of `hydrogen_ml.da3_labels` (files
data/processed/DA3/labels/lowest_sites_{H,N,NH}.csv): one row per adsorbate x slab (bulk, Miller index, shift, top),
target E_min = lowest usable site (converged, anomaly 0, |E_ads| <= 10 eV, robust |z| <= 4). OC20 energies are RPBE
with H2 / N2 gas references (Chanussot et al. 2021), so they are compared with DA1 only through errors and ratios,
never pooled.

1. Features (`features`): from the bulk formula and the slab name only, no DFT result of any system. Composition-
   weighted mean, minimum and spread of the six elemental properties of `hydrogen_ml.da1_bench` (Z, group, period, Pauling
   electronegativity, free-atom d electrons, valence electrons), minority fraction, number of elements, OC20 material
   class (one-hot), and two facet numbers (largest |Miller index|, sum of |Miller indices|) plus the top/bottom flag
   (our pick: OC20 has many facets per bulk, DA1 only fcc(111)).
   Elements: the 37 metals of DA1 (`da1_bench.ELEMENTS`, CRC values) and the 19 other elements of the OC20 bulks
   (`OC20_EXTRA`). Their Pauling values are the CRC Handbook values; the same 19 values (and Z, group, period) are in
   the element database of mendeleev 1.4.0 (`en_pauling`); d electrons from the ground-state
   configurations of that database (3d10 for Ge, As, Se; 4d10 for Sb, Te; none for the others).
2. Model ladder (`model_ladder`): the DA1 ladder (`da1_bench`), with the composition interpolation written for any
   formula (`CompositionInterpolation`: x-weighted pure-element labels from the one-element bulks in training).
   OC20 has no "pure metals always in training" rule: one-element bulks are ordinary rows here.
   No linear scaling from E_N for E_NH here: OC20 computed *N and *NH on different slabs, so few NH slabs have an
   N label on the same slab; `with_scaling` stays available for a check.
3. Splits on slabs (`random_folds`, `group_folds`, `loeo_folds`, `oc20_folds`): random 5-fold; 5-fold grouped by
   bulk (all facets of one bulk together), by reduced composition (polymorphs together) and by element set (one
   chemical system together); leave one element out for the DA1 focus metals; OC20's own validation splits, training
   on the "train" slabs and testing on "val_is" (in-domain bulks) and "val_oos_bulk" (bulks absent from train). Slabs
   whose sites fall in more than one OC20 split (`n_splits > 1`) are kept out of the OC20 folds (train and test).
4. Equal training size across splits (`common_size`, 60 % of the labelled slabs, as DA1).
5. `mate_gaps`: how close two slabs of one bulk are (|y_i - y_j|), against slabs of one composition, one element set,
   and random pairs: the reason a grouped split does or does not raise the error.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import da1_bench as B
from .da1_bench import Fold

# symbol: (Z, group, period, chi, n_d) for the OC20 bulk elements that are not among the 37 DA1 metals
OC20_EXTRA = {
    "H": (1, 1, 1, 2.20, 0), "B": (5, 13, 2, 2.04, 0), "C": (6, 14, 2, 2.55, 0), "N": (7, 15, 2, 3.04, 0),
    "Na": (11, 1, 3, 0.93, 0), "Si": (14, 14, 3, 1.90, 0), "P": (15, 15, 3, 2.19, 0), "S": (16, 16, 3, 2.58, 0),
    "Cl": (17, 17, 3, 3.16, 0), "K": (19, 1, 4, 0.82, 0), "Ca": (20, 2, 4, 1.00, 0), "Ge": (32, 14, 4, 2.01, 10),
    "As": (33, 15, 4, 2.18, 10), "Se": (34, 16, 4, 2.55, 10), "Rb": (37, 1, 5, 0.82, 0), "Sr": (38, 2, 5, 0.95, 0),
    "Sb": (51, 15, 5, 2.05, 10), "Te": (52, 16, 5, 2.10, 10), "Cs": (55, 1, 6, 0.79, 0),
}
ELEMENTS = {**B.ELEMENTS, **OC20_EXTRA}
CLASSES = ("intermetallic", "metalloid", "non-metal", "halide")
FOCUS = ("Ni", "Co", "Fe", "Ru", "Pt")  # held-out elements of the DA1 discussion
TARGETS = ("H", "N", "NH")

_FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")


def element_props(el: str) -> dict:
    """The six properties of `da1_bench.element_props` for any element of `ELEMENTS` (n_val: group for groups 1-12,
    group - 10 for groups 13-17)."""
    z, g, p, chi, nd = ELEMENTS[el]
    return {"Z": z, "group": g, "period": p, "chi": chi, "n_d": nd, "n_val": g if g <= 12 else g - 10}


def parse_formula(formula: str) -> dict:
    """'Te8Pd5Se2' -> {'Te': 8, 'Pd': 5, 'Se': 2} (counts of repeated symbols added); raises on anything else."""
    parts = _FORMULA.findall(formula)
    if not parts or "".join(e + n for e, n in parts) != formula:
        raise ValueError(f"unexpected formula {formula!r}")
    out: dict = {}
    for e, n in parts:
        out[e] = out.get(e, 0) + (int(n) if n else 1)
    return out


def fractions(formula: str) -> dict:
    c = parse_formula(formula)
    tot = sum(c.values())
    return {e: n / tot for e, n in sorted(c.items())}


def miller_numbers(miller: str) -> tuple[int, int]:
    """'(2,1,1)' -> (largest |index|, sum of |indices|)."""
    idx = [abs(int(v)) for v in miller.strip("()").split(",")]
    if len(idx) != 3:
        raise ValueError(f"unexpected Miller index {miller!r}")
    return max(idx), sum(idx)


def slab_features(formula: str, class_name: str, miller: str, top) -> dict:
    """Features of one slab from its bulk formula, OC20 class and slab name only (module docstring)."""
    fr = fractions(formula)
    w = np.array(list(fr.values()), float)
    vals = [element_props(e) for e in fr]
    out = {}
    for p in B.PROPS:
        v = np.array([d[p] for d in vals], float)
        out[f"mean_{p}"] = float(w @ v)
        out[f"min_{p}"] = float(v.min())
        out[f"spread_{p}"] = float(v.max() - v.min())
    out["x_minority"] = float(w.min()) if len(w) > 1 else 0.0
    out["n_el"] = float(len(w))
    for c in CLASSES:
        out[f"is_{c}"] = float(class_name == c)
    mx, sm = miller_numbers(miller)
    out["miller_max"], out["miller_sum"] = float(mx), float(sm)
    out["is_top"] = float(str(top) == "True")
    return out


def features(rows: pd.DataFrame) -> pd.DataFrame:
    """Feature table, one row per input row (columns bulk_symbols, class_name, miller, top); each row depends on its
    own fields only."""
    f = [slab_features(r.bulk_symbols, r.class_name, r.miller, r.top) for r in rows.itertuples()]
    return pd.DataFrame(f, index=rows.index)


FEATURES = list(slab_features("Pt", "intermetallic", "(1,1,1)", True))
CLUSTER_FEATURES = [c for c in FEATURES if not c.startswith(("is_", "miller")) and c not in ("x_minority", "n_el")]


def target_table(lowest: dict, ads: str, column: str = "E_min") -> pd.DataFrame:
    """One row per slab with a label for `ads` (lowest: {"H": df, "N": df, "NH": df} of lowest_sites files).
    Columns in the layout `da1_bench.run_folds` expects: surface (= surface_key), y, pair (= bulk id as text, the
    bootstrap cluster), elements (tuple), is_pure (False everywhere), then bulk_id, composition, element_set, split,
    n_splits, fractions, E_N (the same slab's N label, for the scaling baseline of NH) and the features."""
    b = lowest[ads].dropna(subset=[column]).reset_index(drop=True)
    t = pd.DataFrame({"surface": b.surface_key.astype(str), "y": b[column].to_numpy(float),
                      "pair": b.bulk_id.astype(str), "bulk_id": b.bulk_id.to_numpy(),
                      "composition": b.composition.astype(str), "element_set": b.elements.astype(str),
                      "split": b.split.astype(str), "n_splits": b.n_splits.to_numpy(int),
                      "bulk_symbols": b.bulk_symbols.astype(str)})
    t["elements"] = t.element_set.map(lambda s: tuple(sorted(s.split("-"))))
    t["is_pure"] = False
    t["fractions"] = t.bulk_symbols.map(fractions)
    n = lowest.get("N")
    if n is not None:
        en = n.dropna(subset=[column]).assign(k=lambda d: d.surface_key.astype(str)).set_index("k")[column]
        t["E_N"] = t.surface.map(en).astype(float)
    else:
        t["E_N"] = np.nan
    f = features(b)
    t = pd.concat([t, f.reset_index(drop=True)], axis=1)
    return t.sort_values("surface", ignore_index=True)


def missing_elements(lowest: dict) -> set:
    """Elements of the OC20 bulks that have no entry in `ELEMENTS` (must be empty before features are built)."""
    els = set()
    for d in lowest.values():
        for s in d.bulk_symbols.astype(str):
            els |= set(parse_formula(s))
    return els - set(ELEMENTS)


# --- models ------------------------------------------------------------------------------------------------------
class CompositionInterpolation:
    """E = sum_e x_e E_e with E_e the mean training label of the one-element bulks of e (all their facets). A missing
    element value falls back to the element average, then to the training mean."""

    def fit(self, T, y):
        y = np.asarray(y, float)
        self.ea = B.ElementAverage().fit(T, y)
        one = np.array([len(e) == 1 for e in T.elements])
        d = pd.DataFrame({"el": [e[0] for e in T.elements[one]], "y": y[one]})
        self.pure = d.groupby("el").y.mean().to_dict()
        return self

    def _value(self, e):
        return self.pure.get(e, self.ea.val.get(e, self.ea.m))

    def predict(self, T):
        return np.array([sum(x * self._value(e) for e, x in fr.items()) for fr in T.fractions])


def model_ladder(with_scaling: bool = False) -> dict:
    """The DA1 ladder on the OC20 features (same estimators and settings), comp. interp. for any formula."""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fm(est):
        return B.FeatureModel(est, FEATURES)

    m = {
        "mean": lambda s: B.MeanModel(),
        "1-NN": lambda s: fm(make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=1))),
        "element avg.": lambda s: B.ElementAverage(),
        "comp. interp.": lambda s: CompositionInterpolation(),
        "ridge": lambda s: fm(make_pipeline(StandardScaler(), RidgeCV(alphas=B.RIDGE_ALPHAS))),
        "random forest": lambda s: fm(RandomForestRegressor(random_state=s, **B.RF_PARAMS)),
        "gradient boosting": lambda s: fm(HistGradientBoostingRegressor(random_state=s, **B.GBM_PARAMS)),
    }
    if with_scaling:
        m["N scaling"] = lambda s: B.NScaling()
    return m


# --- splits ------------------------------------------------------------------------------------------------------
SPLIT_ORDER = ["random", "grouped (bulk)", "grouped (composition)", "grouped (element set)",
               "leave one element out", "OC20 val, in domain", "OC20 val, out of domain"]
GROUP_COLUMN = {"grouped (bulk)": "pair", "grouped (composition)": "composition", "grouped (element set)": "element_set"}


def random_folds(T, k: int = 5, seed: int = 0) -> list[Fold]:
    return B.random_folds(T, k, seed)


def group_folds(T, split: str, k: int = 5, seed: int = 0) -> list[Fold]:
    """k-fold over the groups of GROUP_COLUMN[split]: every slab of a group falls in one fold (groups shuffled with
    the seed and dealt round-robin, as `da1_bench.pair_folds`)."""
    g = T[GROUP_COLUMN[split]].astype(str).to_numpy()
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    perm = uniq[rng.permutation(len(uniq))]
    fold_of = {x: i % k for i, x in enumerate(perm)}
    f = np.array([fold_of[x] for x in g])
    idx = np.arange(len(T))
    return [Fold(split, str(i), idx[f != i], idx[f == i]) for i in range(k)]


def loeo_folds(T, elements=FOCUS, min_test: int = 10) -> list[Fold]:
    """Leave one element out (`da1_bench.loeo_folds`): test = slabs whose bulk holds the element, pool = the others."""
    return B.loeo_folds(T, elements=list(elements), min_test=min_test)


def oc20_folds(T) -> list[Fold]:
    """OC20's validation splits: pool = 'train' slabs, tests = 'val_is' and 'val_oos_bulk' slabs, all with their
    sites in one split only."""
    one = T.n_splits.to_numpy() == 1
    s = T.split.to_numpy()
    pool = np.where(one & (s == "train"))[0]
    out = []
    for name, key in (("OC20 val, in domain", "val_is"), ("OC20 val, out of domain", "val_oos_bulk")):
        te = np.where(one & (s == key))[0]
        if len(te):
            out.append(Fold(name, key, pool, te, {}))
    return out


def common_size(T, share: float = 0.6) -> int:
    """Training size shared by every split: 60 % of the labelled slabs (as DA1, our pick)."""
    return int(share * len(T))


def fold_summary(fm: pd.DataFrame) -> pd.DataFrame:
    """`da1_bench.fold_summary` with the DA3 split order."""
    g = fm.groupby(["split", "model"]).MAE
    s = pd.DataFrame({"MAE_median": g.median(), "MAE_q25": g.quantile(0.25), "MAE_q75": g.quantile(0.75),
                      "MAE_mean": g.mean(), "folds": g.size()}).reset_index()
    s["split"] = pd.Categorical(s.split, [x for x in SPLIT_ORDER if x in set(s.split)], ordered=True)
    s["model"] = pd.Categorical(s.model, [x for x in B.MODEL_ORDER if x in set(s.model)], ordered=True)
    return s.sort_values(["split", "model"], ignore_index=True)


def ratio_independent(err_a, groups_a, err_b, groups_b, n_boot: int = 2000, seed: int = 0,
                      level: float = 0.95) -> dict:
    """MAE(a) / MAE(b) for two different test sets (e.g. OC20 out-of-domain vs in-domain validation), with a
    percentile interval from cluster bootstraps that resample the groups (bulks) of each set independently."""
    out = {}
    rng = np.random.default_rng(seed)
    boots = []
    for err, groups in ((err_a, groups_a), (err_b, groups_b)):
        e = np.abs(np.asarray(err, float))
        codes, uniq = pd.factorize(np.asarray(groups))
        s, n = np.bincount(codes, e, len(uniq)), np.bincount(codes, minlength=len(uniq)).astype(float)
        idx = rng.integers(0, len(uniq), (n_boot, len(uniq)))
        boots.append(s[idx].sum(1) / n[idx].sum(1))
    r = boots[0] / boots[1]
    al = (1 - level) / 2
    out["ratio"] = float(np.abs(np.asarray(err_a, float)).mean() / np.abs(np.asarray(err_b, float)).mean())
    out["lo"], out["hi"] = float(np.quantile(r, al)), float(np.quantile(r, 1 - al))
    return out


# --- why grouping does or does not matter -------------------------------------------------------------------------
def mate_gaps(T, n_random: int = 200_000, seed: int = 0) -> pd.DataFrame:
    """Median and quartiles of |y_i - y_j| over pairs of slabs that share a bulk, a composition (other bulk), an
    element set (other composition), and over random pairs of slabs."""
    y = T.y.to_numpy(float)
    rows = []

    def pairs_within(keys, exclude=None):
        d = []
        df = pd.DataFrame({"k": keys, "x": exclude if exclude is not None else np.zeros(len(keys)), "y": y})
        for _, g in df.groupby("k"):
            if len(g) < 2:
                continue
            v, x = g.y.to_numpy(), g.x.to_numpy()
            i, j = np.triu_indices(len(v), 1)
            keep = x[i] != x[j] if exclude is not None else np.ones(len(i), bool)
            d.append(np.abs(v[i] - v[j])[keep])
        return np.concatenate(d) if d else np.array([])

    groups = {
        "same bulk": pairs_within(T.pair.to_numpy()),
        "same composition, other bulk": pairs_within(T.composition.to_numpy(), T.pair.to_numpy()),
        "same element set, other composition": pairs_within(T.element_set.to_numpy(), T.composition.to_numpy()),
    }
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(y), (2, n_random))
    ok = i != j
    groups["random pairs"] = np.abs(y[i[ok]] - y[j[ok]])
    for name, v in groups.items():
        rows.append({"pairs": name, "n_pairs": len(v), "median": float(np.median(v)) if len(v) else np.nan,
                     "q25": float(np.quantile(v, 0.25)) if len(v) else np.nan,
                     "q75": float(np.quantile(v, 0.75)) if len(v) else np.nan})
    return pd.DataFrame(rows)
