"""Tests of the DB1 forecast and RUL protocol on synthetic data (no look-ahead, intervals, thresholds)."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db1_rul as R


def _series(slope_mV_kh=5.0, noise=1.0, n=200, dt=50.0, seed=0, t_start=200.0):
    rng = np.random.default_rng(seed)
    t = t_start + dt * np.arange(n)
    y = slope_mV_kh * (t - t_start) / 1000 + rng.normal(0, noise, n)
    return pd.DataFrame({"time_h": t, "dv_mV": y, "regime": 0})


def test_health_series_drops_transition_and_break_in_and_sets_baseline():
    t = np.arange(0, 20000, 50.0)
    ind = pd.DataFrame({"loop": np.arange(len(t)), "technique": 3, "cycle": 2, "use": True, "time_h": t,
                        "V_3_Tc": 1.9 + 1e-5 * t})
    s = R.health_series(ind, (13000.0, 15000.0), break_in_h=150.0, baseline_h=500.0)
    assert s["time_h"].min() >= 150.0
    assert not ((s["time_h"] >= 13000) & (s["time_h"] < 15000)).any()
    assert set(s["regime"]) == {0, 1} and (s.loc[s["time_h"] >= 15000, "regime"] == 1).all()
    base = np.median(1.9 + 1e-5 * t[(t >= 150) & (t < 500)])
    assert s.attrs["baseline_V"] == pytest.approx(base)


def test_nearest_target_respects_tolerance():
    t = np.array([0.0, 50.0, 100.0, 300.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    got = R.nearest_target(t, y, [49.0, 120.0, 200.0, 310.0], tol_h=25.0)
    assert got[0] == 2.0 and got[1] == 3.0 and np.isnan(got[2]) and got[3] == 4.0


class _Spy:
    """Model that records what it was given and forecasts the true future (to catch look-ahead)."""
    name = "spy"
    extrapolates = True

    def __init__(self):
        self.seen_max = []

    def fit(self, t, y):
        self.seen_max.append(float(np.max(t)))
        self.t0 = float(np.max(t))
        return self

    def predict(self, tf):
        return np.tile(np.zeros(len(R.QUANTILES)), (len(np.atleast_1d(tf)), 1))


def test_rolling_forecasts_never_train_on_points_after_the_origin():
    s = _series()
    spy = _Spy()
    org = R.origins(s, step_h=500.0)
    R.rolling_forecasts(s, [spy], org)
    assert len(spy.seen_max) == len(org)
    assert all(m <= o for m, o in zip(spy.seen_max, org))


def test_reset_trains_on_the_current_regime_only():
    s = pd.concat([_series(n=60), _series(n=60, t_start=5000.0).assign(regime=1)], ignore_index=True)
    t, _ = R.train_slice(s, 6000.0, reset=True)
    assert t.min() >= 5000.0
    t2, _ = R.train_slice(s, 6000.0, reset=False)
    assert t2.min() < 5000.0


def test_training_pairs_only_use_targets_observed_before_the_origin():
    s = _series()
    t, y = s["time_h"].to_numpy(), s["dv_mV"].to_numpy()
    _, _, ti = R.training_pairs(t, y, 500.0, t_origin=5000.0)
    assert (ti + 500.0 <= 5000.0 + R.MATCH_H).all()


@pytest.mark.parametrize("model", [R.LinearTrend(), R.KalmanTrend()])
def test_trend_models_recover_slope_and_cover_about_90_percent(model):
    s = _series(slope_mV_kh=6.0, noise=1.0, n=300)
    org = R.origins(s, step_h=1000.0, min_train_h=3000.0)
    fc = R.rolling_forecasts(s, [model], org, horizons=(500.0, 1000.0))
    sc = R.score(fc)
    assert (sc["mae_mV"] < 1.5).all()
    assert sc["cover_90"].mean() == pytest.approx(0.9, abs=0.12)


def test_linear_slope_in_uV_per_h():
    s = _series(slope_mV_kh=7.0, noise=0.01)
    m = R.LinearTrend().fit(s["time_h"], s["dv_mV"])
    assert m.slope_uV_h == pytest.approx(7.0, rel=1e-3)


def test_particle_filter_linear_tracks_the_trend():
    s = _series(slope_mV_kh=8.0, noise=1.0, n=150)
    m = R.ParticleFilterLaw("linear", n=1000, seed=1).fit(s["time_h"], s["dv_mV"])
    t_end = s["time_h"].iloc[-1]
    q = m.predict([t_end + 1000.0])
    expected = 8.0 * (t_end + 1000.0 - 200.0) / 1000
    assert q[0, 3] == pytest.approx(expected, abs=2.0)
    assert q[0, 0] < q[0, 3] < q[0, 6]


def test_persistence_forecast_is_flat():
    s = _series(n=100)
    m = R.Persistence().fit(s["time_h"], s["dv_mV"])
    q = m.predict(s["time_h"].iloc[-1] + np.array([100.0, 1000.0]))
    assert q[0, 3] == pytest.approx(q[1, 3])


def test_threshold_crossed_twice_is_reported():
    t = np.arange(0, 3000, 50.0)
    y = np.where((t >= 1000) & (t < 1500), 10.0, 0.0) + np.where(t >= 2000, 10.0, 0.0)
    c = R.threshold_crossings(t, y, 5.0, k=3)
    assert c["eol_h"] == pytest.approx(1000.0)  # centred median of 3: two of 950, 1000, 1050 h are above
    assert len(c["up_h"]) == 2 and len(c["down_h"]) == 1


def test_rul_of_a_linear_cell_is_accurate():
    s = _series(slope_mV_kh=10.0, noise=0.3, n=200)
    rul = R.rul_table(s, [R.LinearTrend()], thresholds=(60.0,), step_h=1000.0)
    assert len(rul) > 0
    assert rul["within_alpha"].mean() >= 0.8


def test_wrong_settings_look_better_than_the_right_one():
    s = _series(slope_mV_kh=6.0, noise=1.5, n=260)
    tab = R.wrong_vs_right(s, split_h=8000.0, end_h=13608.0).set_index("setting")
    right = tab.loc["right: chronological, causal, no time, 500 h", "model_mae_mV"]
    assert tab.loc["all four wrong together", "model_mae_mV"] < right


def test_rul_table_counts_an_origin_once_across_a_gap():
    s = _series(slope_mV_kh=10.0, noise=0.1, n=200)
    s = s[(s["time_h"] < 3000) | (s["time_h"] > 4200)].reset_index(drop=True)  # a 1,200 h gap, origins every 250 h
    rul = R.rul_table(s, [R.LinearTrend()], thresholds=(60.0,), step_h=250.0)
    assert not rul["origin_h"].duplicated().any()


def test_predicted_dates_of_a_clean_line():
    s = _series(slope_mV_kh=10.0, noise=0.05, n=200)
    d = R.predicted_dates(R.rul_table(s, [R.LinearTrend()], thresholds=(50.0,)), "linear", 50.0)
    assert (d["origin_h"].diff().dropna() > 0).all()
    assert np.abs(d.loc[d["origin_h"] > 2000, "off_h"]).max() <= 100.0  # the crossing rule waits for two more points
    assert (d["band_h"] >= 0).all() and np.allclose(d["off_h"], d["date_h"] - d["true_h"])


def test_split_date_range_has_one_block_per_date():
    s = _series(slope_mV_kh=7.0, noise=0.5, n=250)
    out = R.split_date_range(s, splits=(5000.0, 6000.0), end_h=12000.0)
    one = R.wrong_vs_right(s, split_h=6000.0, end_h=12000.0)
    got = out[out["split_h"] == 6000.0].reset_index(drop=True)
    assert set(out["split_h"]) == {5000.0, 6000.0} and len(got) == len(one)
    assert np.allclose(got["model_r2"], one["model_r2"])


def test_persistence_gives_its_level_before_it_can_give_an_interval():
    m = R.Persistence().fit(np.arange(4) * 50.0, [0.0, 1.0, 2.0, 3.0])
    q = m.predict([200.0])[0]
    assert np.isfinite(q[R.QUANTILES == 0.5]).all() and np.isnan(q[R.QUANTILES != 0.5]).all()
    fc = pd.DataFrame([{"model": "persistence", "origin_h": 150.0, "horizon_h": 50.0, "target_mV": 4.0,
                        **{f"q{int(round(p * 100)):02d}": v for p, v in zip(R.QUANTILES, q)}}])
    s = R.score(fc).iloc[0]
    assert s["n"] == 1 and s["mae_mV"] == pytest.approx(4.0 - q[R.QUANTILES == 0.5][0])
    assert np.isnan(s["cover_90"])  # no interval: neither a hit nor a miss
    assert R.coverage_curve(fc).empty


def _forecasts():
    """Two models at three origins, a third one that starts late; errors 1, 2 and 3 mV."""
    rows = []
    for name, err, first in (("a", 1.0, 0), ("persistence", 2.0, 0), ("late", 3.0, 1)):
        for k in range(first, 3):
            rows.append({"model": name, "origin_h": 500.0 * k, "horizon_h": 100, "target_mV": 10.0,
                         **{f"q{int(round(p * 100)):02d}": 10.0 + err + 4 * (p - 0.5) for p in R.QUANTILES}})
    return pd.DataFrame(rows)


def test_common_set_keeps_the_origins_of_every_model():
    fc = _forecasts()
    assert len(R.common_set(fc)) == 6 and len(R.common_set(fc, without=("late",))) == 6
    assert set(R.common_set(fc)["origin_h"]) == {500.0, 1000.0}
    assert set(R.common_set(fc, without=("late",))["model"]) == {"a", "persistence"}


def test_paired_difference_and_bootstrap_on_constant_errors():
    d = R.paired_difference(_forecasts(), n_boot=50).set_index("model")
    assert d.loc["a", ["diff_mV", "lo_mV", "hi_mV"]].tolist() == pytest.approx([-1.0, -1.0, -1.0])
    assert d.loc["a", "n_better"] == 2 and d.loc["late", "n_better"] == 0
    b = R.bootstrap_mae(_forecasts(), n_boot=50).set_index("model")
    assert b.loc["late", "mae_lo_mV"] == pytest.approx(3.0) and b.loc["late", "mae_hi_mV"] == pytest.approx(3.0)


def test_rul_summary_counts_a_threshold_never_reached_as_an_infinite_error():
    rul = pd.DataFrame({"model": "m", "threshold_mV": 25.0, "rel_error": [0.1, np.inf, np.inf],
                        "pred_rul_h": [110.0, np.inf, np.inf], "within_alpha": [True, False, False], "in_band": False})
    s = R.rul_summary(rul).iloc[0]
    assert s["n"] == 3 and s["median_abs_rel_error"] == np.inf
    assert s["share_never"] == pytest.approx(2 / 3) and s["alpha_lambda_acc"] == pytest.approx(1 / 3)


def test_level_is_the_mean_of_the_last_points():
    assert R.level([0.0, 0.0, 0.0, 1.0, 2.0, 3.0], k=3) == pytest.approx(2.0)
    assert R.level([5.0], k=3) == pytest.approx(5.0)
