"""DA1 retrospective active learning: how many DFT "calculations" does a search need to find the
alloy surfaces whose N adsorption energy lies in the optimum window, compared with picking at random?

Retrospective, pool-based: every E_N label of the pool is already known (`hydrogen_ml.da1_labels`, column
E_min_kept of data/processed/DA1/labels/lowest_sites_flags.csv); a "calculation" reveals one label. Literature:
`tran_2018_active`, `zhong_2020_accelerated`, `lookman_2019_active`, `niu_2025_bayesian`;
uncertainty of tree ensembles and GPs: `tran_2020_methods`.

1. Pool (`pool_from_table`): one row per surface with a label; a hit is E_N inside OPTIMUM_WINDOW of
   `hydrogen_ml.da1_bench` (bounds included, as `da1_bench.window_pr`). The pure metals are known at the start, are never
   candidates and are not counted as calculations (our pick: the pure metals are the usual seed of a search, as in
   `tran_2018_active`, and the composition models of `da1_bench` always train on them). Candidates = the alloys.
2. Features: the composition features of `da1_bench.features` (from the surface name only).
3. Search (`run_search`): the same random initial set of N_INIT alloys per start for every strategy, then batches of
   BATCH alloys until BUDGET calculations (initial set included). Strategies (`STRATEGIES`):
   - random: BATCH alloys drawn at random from the candidates;
   - greedy: random forest (`da1_bench.RF_PARAMS`), the candidates whose predicted E_N is closest to the window
     centre;
   - RF + P(window): the same forest; P(inside the window) from a normal law with the mean and standard deviation of
     the per-tree predictions (our pick);
   - GP + P(window): scikit-learn GaussianProcessRegressor, constant x Matern(nu = 2.5, one length scale) + white
     noise, normalised target, features standardised on the whole pool (allowed: features need no label), kernel
     refitted by maximum likelihood every round (our pick); P(inside the window) from its predictive mean and sd.
   Top BATCH by score, no diversity term (our pick); ties broken by a random order fixed per start.
4. Metrics (`curves`, `run_metrics`, `strategy_summary`): hits found vs calculations, calculations needed to find
   25 % and 50 % of the hits, enrichment over random at fixed budgets (hits / expected random hits), and the same for
   "cheap" hits (alloys without a platinum-group metal, Re, Au or Ag, `EXPENSIVE`). Random expectations are exact
   (hypergeometric): n K / N hits after n calculations, j (N + 1) / (K + 1) calculations to the j-th hit.

Deterministic given the start index and `seed`: every random draw comes from numpy Generators seeded by them, the
models get fixed random_state values.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from .da1_bench import FEATURES, OPTIMUM_WINDOW, RF_PARAMS

N_INIT = 20  # alloys in the random initial set, the same for every strategy of one start (our pick)
BATCH = 10  # alloys acquired per round (our pick)
BUDGET = 300  # calculations per search, initial set included (our pick: about 18 % of the 1,700 DA1 alloys)
N_STARTS = 20
FRACTIONS = (0.25, 0.50)
BUDGETS = (50, 100, 200, 300)

# Elements that make an alloy "not cheap": the platinum-group metals, Re, Au and Ag (our pick).
EXPENSIVE = frozenset({"Ru", "Rh", "Pd", "Os", "Ir", "Pt", "Re", "Au", "Ag"})

STRATEGIES = ("random", "greedy", "RF + P(window)", "GP + P(window)")
SIGMA_FLOOR = 1e-6  # eV, keeps P(window) defined when every tree agrees

GP_NOISE_BOUNDS = (1e-4, 1.0)
GP_LENGTH_BOUNDS = (1e-1, 1e3)


@dataclass
class Pool:
    """A retrospective pool. X: features (n x d); y: labels; known: labelled at the start, never a candidate, not
    counted (the pure metals); cheap: no element of EXPENSIVE; names: surface names; window: the hit window."""

    X: np.ndarray
    y: np.ndarray
    known: np.ndarray
    cheap: np.ndarray
    names: np.ndarray
    window: tuple = OPTIMUM_WINDOW

    def __post_init__(self):
        self.X = np.asarray(self.X, float)
        self.y = np.asarray(self.y, float)
        self.known = np.asarray(self.known, bool)
        self.cheap = np.asarray(self.cheap, bool)
        self.names = np.asarray(self.names)
        lo, hi = self.window
        self.hit = (self.y >= lo) & (self.y <= hi)
        self.candidates = np.where(~self.known)[0]

    @property
    def n_candidates(self) -> int:
        return len(self.candidates)

    @property
    def n_hits(self) -> int:
        """Hits among the candidates (the ceiling of a search)."""
        return int(self.hit[self.candidates].sum())

    @property
    def n_cheap_hits(self) -> int:
        return int((self.hit & self.cheap)[self.candidates].sum())


def is_cheap(elements) -> bool:
    return not (set(elements) & EXPENSIVE)


def pool_from_table(T: pd.DataFrame, window=OPTIMUM_WINDOW, known_pure: bool = True) -> Pool:
    """Pool from a `da1_bench.target_table` (columns surface, y, elements, is_pure and the features)."""
    known = T.is_pure.to_numpy(bool) if known_pure else np.zeros(len(T), bool)
    return Pool(T[FEATURES].to_numpy(float), T.y.to_numpy(float), known,
                T.elements.map(is_cheap).to_numpy(bool), T.surface.to_numpy(), tuple(window))


def initial_set(pool: Pool, start: int, n_init: int = N_INIT, seed: int = 0) -> np.ndarray:
    """The random initial alloys of one start (pool positions, in calculation order); the same for every strategy."""
    rng = np.random.default_rng([seed, start, 0])
    return rng.choice(pool.candidates, n_init, replace=False)


def p_window(mu, sd, window=OPTIMUM_WINDOW) -> np.ndarray:
    """P(lo <= E <= hi) for E ~ normal(mu, sd)."""
    lo, hi = window
    sd = np.maximum(np.asarray(sd, float), SIGMA_FLOOR)
    mu = np.asarray(mu, float)
    return norm.cdf((hi - mu) / sd) - norm.cdf((lo - mu) / sd)


def rf_predict(Xtr, ytr, Xc, seed: int, params: dict | None = None):
    """Random-forest mean and spread (sd of the per-tree predictions) at Xc."""
    rf = RandomForestRegressor(random_state=seed, **(params or RF_PARAMS)).fit(Xtr, ytr)
    per_tree = np.stack([t.predict(Xc) for t in rf.estimators_])
    return per_tree.mean(0), per_tree.std(0)


def gp_kernel():
    return (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=5.0, length_scale_bounds=GP_LENGTH_BOUNDS, nu=2.5)
            + WhiteKernel(0.05, GP_NOISE_BOUNDS))


def gp_predict(Xtr, ytr, Xc, seed: int):
    """GP predictive mean and sd at Xc (inputs already standardised). Kernel refitted by maximum likelihood, one
    optimiser start (our pick, runtime); convergence warnings at a bound are silenced."""
    gp = GaussianProcessRegressor(gp_kernel(), normalize_y=True, n_restarts_optimizer=0, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(Xtr, ytr)
    mu, sd = gp.predict(Xc, return_std=True)
    return mu, sd, gp.kernel_


def _top(score: np.ndarray, tiebreak: np.ndarray, k: int) -> np.ndarray:
    """Positions (into score) of the k largest scores; ties broken by the smaller tiebreak value."""
    return np.lexsort((tiebreak, -score))[:k]


def run_search(pool: Pool, strategy: str, start: int, n_init: int = N_INIT, batch: int = BATCH,
               budget: int = BUDGET, seed: int = 0, Xs: np.ndarray | None = None):
    """One retrospective search. Returns (picks, rounds):
    picks: DataFrame, one row per calculation in order (order 1..budget, round 0 = initial set, pos = pool position);
    rounds: DataFrame, one row per acquisition round (model MAE on the candidates not yet computed, mean P(window) of
    the batch, hits in the batch).
    Xs: features standardised on the whole pool, for the GP (computed here when None)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; one of {STRATEGIES}")
    budget = min(budget, pool.n_candidates)
    if n_init > budget:
        raise ValueError("initial set larger than the budget")
    centre = 0.5 * (pool.window[0] + pool.window[1])
    init = initial_set(pool, start, n_init, seed)
    rng = np.random.default_rng([seed, start, 1 + STRATEGIES.index(strategy)])
    tiebreak = np.random.default_rng([seed, start, 99]).permutation(len(pool.y))
    if strategy == "GP + P(window)" and Xs is None:
        Xs = StandardScaler().fit_transform(pool.X)
    known = pool.known.copy()
    known[init] = True
    order, rnd = list(init), [0] * len(init)
    rounds = []
    r = 0
    while len(order) < budget:
        r += 1
        k = min(batch, budget - len(order))
        cand = np.where(~known)[0]
        tr = np.where(known)[0]
        mae = mean_p = np.nan
        if strategy == "random":
            # a full batch is drawn and cut to k, so a longer budget repeats the same first picks
            pick = rng.choice(cand, min(batch, len(cand)), replace=False)[:k]
        else:
            mseed = int(100_000 * seed + 1000 * start + r)
            if strategy == "GP + P(window)":
                mu, sd, _ = gp_predict(Xs[tr], pool.y[tr], Xs[cand], mseed)
            else:
                mu, sd = rf_predict(pool.X[tr], pool.y[tr], pool.X[cand], mseed)
            score = -np.abs(mu - centre) if strategy == "greedy" else p_window(mu, sd, pool.window)
            sel = _top(score, tiebreak[cand], k)
            pick = cand[sel]
            mae = float(np.abs(mu - pool.y[cand]).mean())
            mean_p = float(p_window(mu[sel], sd[sel], pool.window).mean())
        known[pick] = True
        order += list(pick)
        rnd += [r] * k
        rounds.append({"strategy": strategy, "start": start, "round": r, "n_calc": len(order), "n_train": len(tr),
                       "MAE_candidates": mae, "mean_P_batch": mean_p, "batch_hits": int(pool.hit[pick].sum())})
    order = np.asarray(order, int)
    picks = pd.DataFrame({"strategy": strategy, "start": start, "order": np.arange(1, len(order) + 1),
                          "round": rnd, "pos": order, "surface": pool.names[order], "y": pool.y[order],
                          "hit": pool.hit[order], "cheap_hit": (pool.hit & pool.cheap)[order]})
    return picks, pd.DataFrame(rounds)


def run_all(pool: Pool, strategies=STRATEGIES, starts=range(N_STARTS), n_init: int = N_INIT, batch: int = BATCH,
            budget: int = BUDGET, seed: int = 0, budget_random: int | None = None, progress=None):
    """Every strategy x start. budget_random: a larger budget for the random strategy (e.g. the whole pool, cheap);
    its first `budget` picks are the same as with `budget`. Returns (picks, rounds, seconds per strategy)."""
    import time

    Xs = StandardScaler().fit_transform(pool.X)
    P, R, secs = [], [], {}
    for s in strategies:
        t0 = time.perf_counter()
        b = budget_random if (s == "random" and budget_random) else budget
        for st in starts:
            p, r = run_search(pool, s, st, n_init, batch, b, seed, Xs)
            P.append(p)
            R.append(r)
        secs[s] = time.perf_counter() - t0
        if progress:
            progress(s, secs[s])
    return pd.concat(P, ignore_index=True), pd.concat(R, ignore_index=True), secs


# --- metrics -----------------------------------------------------------------------------------------------------
def hits_curve(hit_in_order, n_max: int | None = None) -> np.ndarray:
    """Cumulative hits after n = 0, 1, ..., n_max calculations (index n)."""
    h = np.asarray(hit_in_order, int)
    n_max = len(h) if n_max is None else n_max
    return np.r_[0, np.cumsum(h[:n_max])]


def curves(picks: pd.DataFrame, n_max: int) -> pd.DataFrame:
    """Long table: strategy, start, n_calc (0..n_max), hits, cheap_hits."""
    out = []
    for (s, st), g in picks.groupby(["strategy", "start"], sort=False):
        g = g.sort_values("order")
        n = min(n_max, len(g))
        out.append(pd.DataFrame({"strategy": s, "start": st, "n_calc": np.arange(n + 1),
                                 "hits": hits_curve(g.hit, n), "cheap_hits": hits_curve(g.cheap_hit, n)}))
    return pd.concat(out, ignore_index=True)


def calcs_to(curve: np.ndarray, j: int) -> float:
    """First number of calculations at which the cumulative hits reach j (NaN if never)."""
    idx = np.flatnonzero(np.asarray(curve) >= j)
    return float(idx[0]) if len(idx) else np.nan


def target_hits(K: int, frac: float) -> int:
    return int(math.ceil(frac * K))


def expected_random_hits(n, K: int, N: int):
    """Expected hits after n random calculations from N candidates holding K hits (hypergeometric mean)."""
    return np.asarray(n, float) * K / N


def expected_random_calcs(j: int, K: int, N: int) -> float:
    """Expected number of random calculations to the j-th hit (negative hypergeometric): j (N + 1) / (K + 1)."""
    return j * (N + 1) / (K + 1)


def run_metrics(picks: pd.DataFrame, pool: Pool, budgets=BUDGETS, fractions=FRACTIONS) -> pd.DataFrame:
    """One row per strategy x start: hits and cheap hits at each budget, enrichment over random at each budget,
    calculations to each fraction of the hits and of the cheap hits (NaN = not reached within the run)."""
    N, K, Kc = pool.n_candidates, pool.n_hits, pool.n_cheap_hits
    rows = []
    for (s, st), g in picks.groupby(["strategy", "start"], sort=False):
        g = g.sort_values("order")
        c, cc = hits_curve(g.hit), hits_curve(g.cheap_hit)
        row = {"strategy": s, "start": st, "n_run": len(g)}
        for b in budgets:
            ok = b <= len(g)
            row[f"hits@{b}"] = int(c[b]) if ok else np.nan
            row[f"EF@{b}"] = c[b] / expected_random_hits(b, K, N) if ok else np.nan
            row[f"cheap@{b}"] = int(cc[b]) if ok else np.nan
            row[f"EFcheap@{b}"] = cc[b] / expected_random_hits(b, Kc, N) if ok else np.nan
        for f in fractions:
            row[f"calcs_to_{int(100 * f)}%"] = calcs_to(c, target_hits(K, f))
            row[f"cheap_calcs_to_{int(100 * f)}%"] = calcs_to(cc, target_hits(Kc, f))
        rows.append(row)
    return pd.DataFrame(rows)


def strategy_summary(rm: pd.DataFrame, pool: Pool, budget: int = BUDGET, budgets=BUDGETS,
                     fractions=FRACTIONS) -> pd.DataFrame:
    """Median and interquartile range over starts per strategy, plus the exact random expectation as a last row.
    calcs_to_X%: median over the starts that reached it; reached_X%: share of starts that reached it within
    `budget` calculations."""
    N, K, Kc = pool.n_candidates, pool.n_hits, pool.n_cheap_hits
    rows = []
    for s, g in rm.groupby("strategy", sort=False):
        row = {"strategy": s, "starts": len(g)}
        for b in budgets:
            for col in (f"hits@{b}", f"EF@{b}", f"cheap@{b}", f"EFcheap@{b}"):
                v = g[col].dropna()
                row[f"{col} median"] = v.median() if len(v) else np.nan
                row[f"{col} q25"] = v.quantile(0.25) if len(v) else np.nan
                row[f"{col} q75"] = v.quantile(0.75) if len(v) else np.nan
        for f in fractions:
            for pre in ("", "cheap_"):
                v = g[f"{pre}calcs_to_{int(100 * f)}%"]
                row[f"{pre}calcs_to_{int(100 * f)}% median"] = v.median()
                row[f"{pre}calcs_to_{int(100 * f)}% q25"] = v.quantile(0.25)
                row[f"{pre}calcs_to_{int(100 * f)}% q75"] = v.quantile(0.75)
                row[f"{pre}reached_{int(100 * f)}% within {budget}"] = float((v <= budget).mean())
        rows.append(row)
    exp = {"strategy": "random, exact expectation", "starts": np.nan}
    for b in budgets:
        exp[f"hits@{b} median"] = float(expected_random_hits(b, K, N))
        exp[f"EF@{b} median"] = 1.0
        exp[f"cheap@{b} median"] = float(expected_random_hits(b, Kc, N))
        exp[f"EFcheap@{b} median"] = 1.0
    for f in fractions:
        exp[f"calcs_to_{int(100 * f)}% median"] = expected_random_calcs(target_hits(K, f), K, N)
        exp[f"cheap_calcs_to_{int(100 * f)}% median"] = expected_random_calcs(target_hits(Kc, f), Kc, N)
    rows.append(exp)
    return pd.DataFrame(rows)


def band(cv: pd.DataFrame, col: str = "hits") -> pd.DataFrame:
    """Median and interquartile range over starts of a curve column, per strategy x n_calc."""
    q = cv.groupby(["strategy", "n_calc"], sort=False)[col].quantile([0.25, 0.5, 0.75]).unstack()
    return q.rename(columns={0.25: "q25", 0.5: "median", 0.75: "q75"}).reset_index()
