"""Tests of the transfer to an unseen cell on synthetic curves: columns, one model per run, what is flagged."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import transfer as TR


def _curves(t, rate_uv_h, seed):
    rng = np.random.default_rng(seed)
    rise = rate_uv_h * 1e-3 * t
    return pd.DataFrame({"time_h": t, "V_1_mV": 1600 + rise + rng.normal(0, 1, len(t)),
                         "V_3_mV": 1900 + rise + rng.normal(0, 1, len(t)),
                         "HFR_1_mohm_cm2": 120 + rng.normal(0, 0.5, len(t))})


def test_db1_curve_table_leaves_out_break_in_transition_and_unused_curves():
    c = pd.DataFrame({"time_h": [100.0, 200.0, 300.0, 14000.0, 16000.0], "use": [True, True, False, True, True],
                      "V_1": 1.6, "V_3_Tc": 1.9, "HFR_1_mohm_cm2": 120.0})
    out = TR.db1_curve_table(c)
    assert out["time_h"].tolist() == [200.0, 16000.0]
    assert out["V_1_mV"].iloc[0] == pytest.approx(1600.0) and out["V_3_mV"].iloc[0] == pytest.approx(1900.0)


def test_a_frozen_detector_drowns_in_the_drift_of_a_faster_cell():
    old = TR.trailing_residuals(_curves(np.arange(0.0, 8000.0, 10.0), 5.0, 0))
    new = _curves(np.arange(0.0, 1300.0, 10.0), 400.0, 1)
    lab1, lab7 = np.full(len(old), -1), np.full(len(new), -1)
    lab7[(new["time_h"] >= 860) & (new["time_h"] <= 880)] = 1
    events = {k: [0] for k in ("DB1 (own test period)", "DB7, frozen DB1 detector", "DB7, re-calibrated")}
    out = TR.transfer_runs(old, lab1, TR.trailing_residuals(new), lab7)
    m = TR.transfer_metrics(out["runs"], events).set_index("run")
    assert (out["runs"]["DB7, re-calibrated"]["time_h"] >= TR.CALIB_H).all()
    assert m.loc["DB1 (own test period)", "normal_flagged_pct"] < 5
    assert m.loc["DB7, frozen DB1 detector", "normal_flagged_pct"] > 90
    # the line takes the drift out, so the same frozen detector is usable again
    line = TR.transfer_runs(TR.trend_residuals(_curves(np.arange(0.0, 8000.0, 10.0), 5.0, 0)), lab1, TR.trend_residuals(new), lab7)
    assert TR.transfer_metrics(line["runs"], events).set_index("run").loc["DB7, frozen DB1 detector", "normal_flagged_pct"] < 10
