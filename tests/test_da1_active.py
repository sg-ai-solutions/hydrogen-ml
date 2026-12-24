"""Tests for hydrogen_ml.da1_active and hydrogen_ml.figures_catalysts_active on a small synthetic pool. Fast; no DA1 file needed.

The figure test runs with strict=False, so it passes on machines without Times New Roman; run the figure with strict=True
to check the real font.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from hydrogen_ml import da1_active as A  # noqa: E402
from hydrogen_ml import figures_catalysts_active as FA  # noqa: E402

N_INIT, BATCH, BUDGET = 8, 5, 40
STARTS = range(3)


def _pool(n=160, d=4, n_known=6, seed=0):
    """Smooth synthetic label y = f(X) + noise; about a quarter of the candidates fall in [-1, 0]."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = 1.2 * X[:, 0] - 0.6 * X[:, 1] ** 2 + 0.3 * X[:, 2] - 0.2 + rng.normal(0, 0.1, n)
    known = np.zeros(n, bool)
    known[:n_known] = True
    cheap = X[:, 3] > 0
    return A.Pool(X, y, known, cheap, np.array([f"s{i}" for i in range(n)]), (-1.0, 0.0))


@pytest.fixture(scope="module")
def pool():
    return _pool()


@pytest.fixture(scope="module")
def runs(pool):
    picks, rounds, _ = A.run_all(pool, A.STRATEGIES, STARTS, N_INIT, BATCH, BUDGET, seed=0)
    return picks, rounds


def test_pool_counts(pool):
    assert pool.n_candidates == 160 - 6
    assert 0 < pool.n_hits < pool.n_candidates
    assert pool.n_cheap_hits <= pool.n_hits
    assert set(pool.candidates).isdisjoint(np.where(pool.known)[0])
    assert A.is_cheap(("Co", "Ni")) and not A.is_cheap(("Ni", "Pt")) and not A.is_cheap(("Ag",))


def test_budget_respected_and_no_repeat(runs, pool):
    picks, rounds = runs
    known = set(np.where(pool.known)[0])
    for (s, st), g in picks.groupby(["strategy", "start"]):
        assert len(g) == BUDGET and g.order.tolist() == list(range(1, BUDGET + 1))
        assert g.pos.is_unique  # never an already-labelled candidate
        assert known.isdisjoint(g.pos)  # never a pure metal (known at the start)
        assert (g["round"] == 0).sum() == N_INIT
        assert g[g["round"] > 0].groupby("round").size().max() <= BATCH
    assert (rounds.n_calc <= BUDGET).all()


def test_budget_not_multiple_of_batch(pool):
    p, _ = A.run_search(pool, "greedy", 0, n_init=7, batch=5, budget=23)
    assert len(p) == 23 and p.pos.is_unique


def test_same_initial_set_for_all_strategies(runs, pool):
    picks, _ = runs
    for st in STARTS:
        sets = {s: tuple(g.sort_values("order").pos[:N_INIT]) for s, g in picks[picks.start == st].groupby("strategy")}
        assert len(set(sets.values())) == 1
        assert sets["random"] == tuple(A.initial_set(pool, st, N_INIT, 0))
    assert set(A.initial_set(pool, 0, N_INIT)) != set(A.initial_set(pool, 1, N_INIT))


def test_deterministic(pool):
    for s in A.STRATEGIES:
        a, ra = A.run_search(pool, s, 1, N_INIT, BATCH, BUDGET, seed=3)
        b, rb = A.run_search(pool, s, 1, N_INIT, BATCH, BUDGET, seed=3)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(ra, rb)
    # another seed gives another initial set
    assert set(A.initial_set(pool, 1, N_INIT, seed=3)) != set(A.initial_set(pool, 1, N_INIT, seed=4))


def test_random_longer_budget_extends_same_picks(pool):
    short, _ = A.run_search(pool, "random", 2, N_INIT, BATCH, BUDGET)
    long, _ = A.run_search(pool, "random", 2, N_INIT, BATCH, pool.n_candidates)
    assert len(long) == pool.n_candidates and long.pos.is_unique
    assert long.pos[:BUDGET].tolist() == short.pos.tolist()
    assert int(long.hit.sum()) == pool.n_hits  # the whole pool: every hit found


def test_random_baseline_expectation(pool):
    N, K = pool.n_candidates, pool.n_hits
    assert A.expected_random_hits(N, K, N) == pytest.approx(K)
    assert A.expected_random_calcs(K, K, N) == pytest.approx(K * (N + 1) / (K + 1))
    # Monte Carlo over many random searches: the mean curve follows n K / N
    curves = np.array([A.hits_curve(A.run_search(pool, "random", st, N_INIT, BATCH, BUDGET)[0].hit)
                       for st in range(300)])
    n = np.arange(BUDGET + 1)
    sd = np.sqrt(n * (K / N) * (1 - K / N) / 300) + 1e-9
    assert np.all(np.abs(curves.mean(0) - A.expected_random_hits(n, K, N)) < 4.5 * sd + 1e-6)


def test_models_beat_random_on_a_learnable_pool(runs):
    picks, _ = runs
    h = picks.groupby("strategy").hit.sum() / len(STARTS)
    for s in ("greedy", "RF + P(window)", "GP + P(window)"):
        assert h[s] > h["random"]


def test_p_window_and_top():
    p = A.p_window([-0.5, 5.0, -0.5], [0.1, 0.1, 0.0])
    assert p[0] == pytest.approx(1.0, abs=1e-5) and p[1] == pytest.approx(0.0, abs=1e-9) and p[2] == 1.0
    sel = A._top(np.array([0.2, 0.9, 0.9, 0.1]), np.array([3, 2, 1, 0]), 2)
    assert sel.tolist() == [2, 1]  # equal scores: smaller tiebreak first


def test_metrics(runs, pool):
    picks, _ = runs
    cv = A.curves(picks, BUDGET)
    assert (cv.groupby(["strategy", "start"]).hits.apply(lambda v: np.all(np.diff(v) >= 0))).all()
    assert (cv.n_calc.max() == BUDGET) and (cv[cv.n_calc == 0].hits == 0).all()
    rm = A.run_metrics(picks, pool, budgets=(20, 40), fractions=(0.1,))
    assert len(rm) == len(A.STRATEGIES) * len(STARTS)
    r = rm.iloc[0]
    assert r["EF@40"] == pytest.approx(r["hits@40"] / A.expected_random_hits(40, pool.n_hits, pool.n_candidates))
    assert A.calcs_to(np.array([0, 0, 1, 1, 2]), 2) == 4.0 and np.isnan(A.calcs_to(np.array([0, 1]), 2))
    s = A.strategy_summary(rm, pool, budget=40, budgets=(20, 40), fractions=(0.1,))
    assert s.strategy.iloc[-1] == "random, exact expectation" and s["EF@40 median"].iloc[-1] == 1.0


def test_unknown_strategy(pool):
    with pytest.raises(ValueError):
        A.run_search(pool, "bayes", 0)


@pytest.mark.parametrize("band_style", ["fill", "bars"])
def test_active_learning_figure_runs(runs, pool, band_style, tmp_path):
    picks, _ = runs
    cv = A.curves(picks, BUDGET)
    fig, paths = FA.figure_active_learning(cv, pool.n_hits, pool.n_candidates, K_cheap=pool.n_cheap_hits, budget=BUDGET,
                              band_style=band_style, folder=tmp_path, strict=False, save=False)
    assert paths == [] and len(fig.axes) == 2
    d = fig.drawn["drawn"]["hits"]
    assert set(d) == set(A.STRATEGIES)
    med = cv[cv.n_calc == BUDGET].groupby("strategy").hits.median()
    assert all(d[s]["median_at_budget"] == pytest.approx(med[s]) for s in d)
    w_mm = fig.get_size_inches()[0] * 25.4
    assert w_mm <= 117.0 + 1e-6
    plt.close(fig)
    fig1, _ = FA.figure_active_learning(cv, pool.n_hits, pool.n_candidates, budget=BUDGET, strict=False, save=False)
    assert len(fig1.axes) == 1
    plt.close(fig1)


def test_the_seed_reaches_the_models(monkeypatch):
    seen = []
    monkeypatch.setattr(A, "rf_predict", lambda X, y, Xc, seed: seen.append(seed) or (np.zeros(len(Xc)), np.ones(len(Xc))))
    pool = _pool()
    for seed in (0, 7):
        A.run_search(pool, "greedy", 2, n_init=20, batch=10, budget=30, seed=seed)
    assert seen == [2001, 702001]
