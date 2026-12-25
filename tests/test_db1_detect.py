"""Tests of the DB1 fault-detection protocol on synthetic data (healthy-only training, causal residuals, metrics)."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db1_detect as D


def _holds(n_loops=120, per_loop=20, drift_per_kh=0.0, seed=0, step=None):
    """Synthetic 2 V holds: 20 holds 1.04 h apart per loop, loops 50 h apart; optional drift and an injected step."""
    rng = np.random.default_rng(seed)
    rows = []
    for lp in range(n_loops):
        for c in range(per_loop):
            t = 2.0 + 50.0 * lp + 1.04 * c + rng.normal(0, 0.005)  # logging jitter
            j = 3.6 - drift_per_kh * t / 1000 + rng.normal(0, 0.005)
            temp = 80 + rng.normal(0, 0.1)
            hfr = 120 + rng.normal(0, 0.5)
            if step and step[0] <= t <= step[1]:
                hfr += 15.0
            rows.append((lp, c, t, j, temp, hfr))
    d = pd.DataFrame(rows, columns=["loop", "cycle", "time_h", "j_A_cm2", "temp_C", "hfr_mohm_cm2"])
    d["gap_h"] = np.r_[np.nan, np.diff(d["time_h"])]
    d["new_loop"] = np.r_[1, (np.diff(d["loop"]) != 0).astype(int)]
    return d


def _events(rows):
    ev = pd.DataFrame(rows, columns=["time_h", "end_h", "event"])
    return D.typed_events(ev)


def test_event_types_cover_the_documented_events():
    from hydrogen_ml import db1
    ev = D.typed_events(db1.events_table())
    assert (ev["type"] != "other").all()
    assert ev["unplanned"].sum() == 14 and (~ev["unplanned"]).sum() == 11


def test_windows_reach_the_first_hold_after_the_event():
    t = np.array([0.0, 1.0, 2.0, 50.0, 51.0, 100.0])
    ev = D.add_windows(_events([(10.0, 12.0, "laboratory power fail")]), t, pre_h=1.0, post_h=24.0)
    assert ev["win_a"].iloc[0] == 9.0 and ev["win_b"].iloc[0] == 50.0 + 24.0
    lab = D.label_rows(t, ev)
    assert list(lab) == [-1, -1, -1, 0, 0, -1]


def test_residuals_are_causal():
    d = _holds(n_loops=10)
    r1 = D.trailing_residuals(d)
    d2 = d.copy()
    d2.loc[d2.index[-1], "hfr_mohm_cm2"] += 100.0  # change the future
    r2 = D.trailing_residuals(d2)
    a, b = r1["res_hfr_mohm_cm2"].to_numpy()[:-1], r2["res_hfr_mohm_cm2"].to_numpy()[:-1]
    assert np.allclose(a, b, equal_nan=True)  # nothing before the last row moved


def test_no_training_on_event_rows_and_step_is_detected():
    d = D.trailing_residuals(_holds(step=(3000.0, 3020.0)))
    ev = D.add_windows(_events([(2999.0, 3021.0, "laboratory power fail")]), d["time_h"])
    lab = D.label_rows(d["time_h"], ev)
    for make in (lambda: D.ResidualZ("residual"), lambda: D.PCAMonitor("residual"), lambda: D.IForest("residual")):
        run = D.run_detector(d, lab, make, "rebaselined")
        assert (run["fit_to_h"] <= run["time_h"] + 1e-9).all()  # each block fitted on its past only
        res = D.evaluate(run, ev, 0.99)
        assert res["detection_rate"] == 1.0
        assert res["per_event"]["delay_h"].iloc[0] < 5.0


def test_drift_drowns_a_frozen_raw_detector_but_not_a_residual_one():
    d = D.trailing_residuals(_holds(n_loops=200, drift_per_kh=10.0))  # j falls 0.1 A/cm2 over 10,000 h
    ev = D.add_windows(_events([(9000.0, 9001.0, "laboratory power fail")]), d["time_h"])
    lab = D.label_rows(d["time_h"], ev)
    frozen = D.evaluate(D.run_detector(d, lab, lambda: D.PCAMonitor("raw"), "frozen"), ev, 0.99)
    rebased = D.evaluate(D.run_detector(d, lab, lambda: D.PCAMonitor("raw"), "rebaselined"), ev, 0.99)
    resid = D.evaluate(D.run_detector(d, lab, lambda: D.ResidualZ("residual"), "frozen"), ev, 0.99)
    assert frozen["false_alarm_share_rows"] > 0.8
    assert rebased["false_alarm_share_rows"] < frozen["false_alarm_share_rows"]  # helps, but does not cure drift
    assert resid["false_alarm_share_rows"] < 0.05


def test_gap_check_flags_a_missing_stretch():
    d = _holds(n_loops=80)
    d = d[~((d["time_h"] > 3000) & (d["time_h"] < 3040))].reset_index(drop=True)
    d["gap_h"] = np.r_[np.nan, np.diff(d["time_h"])]
    d["new_loop"] = np.r_[1, (np.diff(d["loop"]) != 0).astype(int)]
    ev = D.add_windows(_events([(3000.0, 3040.0, "measurement PC failure")]), d["time_h"])
    lab = D.label_rows(d["time_h"], ev)
    res = D.evaluate(D.run_detector(d, lab, D.GapCheck, "frozen"), ev, 0.999)
    assert res["detection_rate"] == 1.0
    assert res["false_alarm_share_rows"] < 0.01


def test_episodes_merge_close_alarms():
    assert list(D.episodes([1.0, 2.0, 3.0, 20.0, 21.0, 40.0], gap_h=6.0)) == [1.0, 20.0, 40.0]
    assert len(D.episodes([])) == 0


def test_combined_detector_is_the_or_of_its_parts():
    d = D.trailing_residuals(_holds(step=(3000.0, 3020.0)))
    ev = D.add_windows(_events([(2999.0, 3021.0, "laboratory power fail")]), d["time_h"])
    lab = D.label_rows(d["time_h"], ev)
    a = D.run_detector(d, lab, lambda: D.ResidualZ("residual"), "frozen")
    b = D.run_detector(d, lab, D.GapCheck, "frozen")
    c = D.combine_runs([a, b], "both")
    t = set(c["time_h"])
    alarm_a = set(a.loc[a["score"] > a["thr_0.99"], "time_h"]) & t
    alarm_b = set(b.loc[b["score"] > b["thr_0.99"], "time_h"]) & t
    alarm_c = set(c.loc[c["score_0.99"] > 1.0, "time_h"])
    assert alarm_c == alarm_a | alarm_b


def test_kde_limit_is_near_the_empirical_quantile():
    x = np.random.default_rng(1).chisquare(2, 5000)
    assert D.kde_limit(x, 0.95) == pytest.approx(np.quantile(x, 0.95), rel=0.08)


def test_wilson_interval_known_values():
    lo, hi = D.wilson_interval(11, 13)
    assert lo == pytest.approx(0.578, abs=0.001) and hi == pytest.approx(0.957, abs=0.001)
    assert D.wilson_interval(0, 10)[0] == pytest.approx(0.0, abs=1e-9)


def _chance_case(alarm_share, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, 10000.0, 2.0)
    ev = pd.DataFrame({"event_id": [0, 1], "type": "x", "unplanned": True, "time_h": [2000.0, 6000.0],
                       "win_a": [1999.0, 5999.0], "win_b": [2049.0, 6049.0]})
    lab = np.full(len(t), -1)
    for i, e in ev.iterrows():
        lab[(t >= e["win_a"]) & (t <= e["win_b"])] = i
    score = (rng.random(len(t)) < alarm_share).astype(float)
    return pd.DataFrame({"time_h": t, "event_id": lab, "score": score, "thr_0.99": 0.5}), ev


def test_chance_detections_follow_the_false_alarm_rate():
    none, _ev = _chance_case(0.0)
    assert D.chance_detections(none, _ev, 0.99)["mean_hits"] == 0.0
    every, _ev = _chance_case(1.0)
    c = D.chance_detections(every, _ev, 0.99)
    assert c["n_events"] == 2 and c["mean_hits"] == 2.0 and c["p_at_least"](2) == 1.0
    some, _ev = _chance_case(0.01)  # 25 rows per window, 1 % alarms: a window is hit with p = 1 - 0.99^25 = 0.22
    assert D.chance_detections(some, _ev, 0.99)["mean_hits"] == pytest.approx(2 * 0.22, abs=0.15)


def test_chance_detections_stop_when_no_stretch_is_free_of_events():
    run, ev = _chance_case(0.01)
    run["event_id"] = np.where(np.arange(len(run)) % 10 == 0, 0, -1)  # an event row every 20 h, windows of 50 h
    with pytest.raises(ValueError, match="no stretch"):
        D.chance_detections(run, ev, 0.99, n_draws=20)


def test_a_skipped_refit_keeps_the_window_of_the_model_in_use():
    d = D.trailing_residuals(_holds(n_loops=100))
    lab = np.where((d["time_h"] >= 2300) & (d["time_h"] < 3300), 0, -1)  # no normal row in the first test block
    run = D.run_detector(d, lab, lambda: D.ResidualZ("residual"), "rebaselined")
    second = run[(run["time_h"] >= 3300) & (run["time_h"] < 4300)]
    assert (second["fit_to_h"] == 2300.0).all()


def test_evaluate_counts_episodes_delays_and_false_alarms():
    # one row per hour; an unplanned event with three alarm episodes, one with a single alarm, planned work with
    # one alarm, and two false alarms outside every window
    t = np.arange(0.0, 1001.0)
    ev = pd.DataFrame({"event_id": [0, 1, 2], "type": ["power", "power", "bench"], "unplanned": [True, True, False],
                       "time_h": [100.0, 300.0, 500.0], "win_a": [100.0, 300.0, 500.0],
                       "win_b": [150.0, 350.0, 600.0]})
    lab = np.full(len(t), -1)
    for i, e in ev.iterrows():
        lab[(t >= e["win_a"]) & (t <= e["win_b"])] = i
    score = np.isin(t, [102.0, 103.0, 120.0, 140.0, 306.0, 550.0, 700.0, 900.0]).astype(float)
    r = D.evaluate(pd.DataFrame({"time_h": t, "event_id": lab, "score": score, "thr_0.99": 0.5}), ev, 0.99)
    assert r["detection_rate"] == 1.0
    assert (r["true_episodes"], r["planned_episodes"], r["false_episodes"]) == (4, 1, 2)
    assert r["false_episode_share"] == pytest.approx(2 / 6)  # 2 / 4 if the two detected events were counted instead
    assert r["false_alarms_per_1000h"] == pytest.approx(1000 * 2 / 800)  # 1,000 h less windows of 50, 50 and 100 h
    assert r["median_delay_h"] == pytest.approx(4.0)  # delays of 2 and 6 h
