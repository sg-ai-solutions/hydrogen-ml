"""Tests of the DB4 (IEEE PHM 2014, FCLAB fuel-cell stacks) readers, cleaning, RUL protocol and PHM score, on
synthetic data only (plus the published numbers of Wang et al. 2020)."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db1_rul, db4

HEAD = ["Time (h)", "U1 (V)", "U2 (V)", "U3 (V)", "U4 (V)", "U5 (V)", "Utot (V)", "J (A/cm\uff72)", "I (A)"]


def ageing_frame(t, v_cell=0.66, i=70.0):
    n = len(t)
    cells = {f"U{k}": np.full(n, v_cell) for k in range(1, 6)}
    df = pd.DataFrame({"time_h": t, **cells})
    df["Utot"] = df[[f"U{k}" for k in range(1, 6)]].sum(axis=1)
    df["J"] = i / 100.0
    df["I"] = i
    return df


def test_read_table_csv_and_xlsx(tmp_path):
    csv = tmp_path / "FC2_Ageing_part2.csv"
    csv.write_text("\ufeff" + ";".join(HEAD) + "\n505,25;0,653;0,648;0,647;0,647;0,635;3,23;0,7;70,066\n",
                   encoding="utf-8")
    d = db4.read_table(csv)
    assert list(d.columns) == ["Time", "U1", "U2", "U3", "U4", "U5", "Utot", "J", "I"]
    assert d["Time"].iloc[0] == pytest.approx(505.25) and d["I"].iloc[0] == pytest.approx(70.066)
    xl = tmp_path / "FC1_Pola_T000.xlsx"
    pd.DataFrame([[0.6, 0.6, 0.6, 0.6, 0.6, 3.0, 100.0, 1.0]],
                 columns=["U1 (V)", "U2 (V)", "U3 (V)", "U4 (V)", "U5 (V)", "Ustack (V)", "I (A)", "J (A/cm2)"]
                 ).to_excel(xl, index=False)
    p = db4.read_table(xl)
    assert "Utot" in p.columns and p["Utot"].iloc[0] == pytest.approx(3.0)


def test_list_files_parses_names(tmp_path):
    for stack, sub in db4.STACK_DIRS.items():
        (tmp_path / sub).mkdir()
        for name in (f"{stack}_EIS70A_prepola_T048.xlsx", f"{stack}_Pola_T1016.xlsx", f"{stack}_Ageing_part1.xlsx",
                     "notes.txt"):
            (tmp_path / sub / name).write_bytes(b"x")
    inv = db4.list_files(tmp_path)
    assert len(inv) == 6 and set(inv["kind"]) == {"eis", "pola", "ageing"}
    e = inv[inv["kind"] == "eis"].iloc[0]
    assert e["current_A"] == 70 and e["eis_when"] == "pre" and e["t_label_h"] == 48
    assert inv.loc[inv["kind"] == "pola", "t_label_h"].tolist() == [1016, 1016]


def test_clean_drops_current_off_and_repeated_times():
    t = np.r_[np.arange(0, 2, 0.01), [1.0]]  # 1.0 h logged twice
    raw = ageing_frame(t)
    raw.loc[50:52, "I"] = 0.1  # characterisation edge, current off
    raw.loc[50:52, "Utot"] = 4.5
    d, rep = db4.clean_ageing(raw)
    assert rep["rows_current_off"] == 3 and rep["rows_repeated_time"] == 1
    assert d["time_h"].is_monotonic_increasing and d["Utot"].max() < 4.0
    assert len(d) == len(raw) - 4


def test_characterisation_events_window():
    t = np.r_[np.arange(0, 600, 0.1), [36.0, 343.0]]
    raw = ageing_frame(t)
    raw.loc[(raw["time_h"] > 505.0) & (raw["time_h"] < 505.3), "I"] = 0.0  # shifted 10 h from the nominal 515 h
    ev = db4.characterisation_events(raw, "FC2")
    got = dict(zip(ev["nominal_h"], ev["event_h"]))
    assert got[35] == pytest.approx(36.0) and got[343] == pytest.approx(343.0)
    assert got[515] == pytest.approx(505.1, abs=0.01)
    assert np.isnan(got[666]) and np.isnan(got[1016])


def test_hourly_and_loss_series():
    t = np.arange(0, 10, 0.25)
    raw = ageing_frame(t)
    raw["U1"] = 0.66 - 0.001 * np.floor(t)  # cell 1 loses 1 mV per hour
    raw["Utot"] = raw[[f"U{k}" for k in range(1, 6)]].sum(axis=1)
    h = db4.hourly(raw)
    assert len(h) == 10 and h["time_h"].tolist()[:2] == [0.5, 1.5]
    assert h["Ucells"].iloc[3] == pytest.approx(3.3 - 0.003)
    assert h["Pcells"].iloc[0] == pytest.approx(3.3 * 70.0)
    s = db4.loss_series(h, "Ucells", mask_h=0.0)
    assert s["dv_mV"].to_numpy() == pytest.approx(np.arange(10.0))
    s2 = db4.loss_series(h, "Ucells", events_h=[2.0], mask_h=3.0)
    assert s2["time_h"].tolist() == [0.5, 1.5, 5.5, 6.5, 7.5, 8.5, 9.5]
    sb = db4.loss_series(h, "Ucells", mask_h=0.0, bin_h=2.0)
    assert sb["dv_mV"].tolist() == pytest.approx([0.5, 2.5, 4.5, 6.5, 8.5])
    # a relative power loss of x % maps to x % of the first-hour Ucells
    assert db4.loss_series(h, "Pcells", mask_h=0.0)["dv_mV"].to_numpy() == pytest.approx(np.arange(10.0))
    assert db4.threshold_levels(h, (1.0,))[0] == pytest.approx(33.0)
    with pytest.raises(ValueError):
        db4.loss_pct(h, "bogus")


def test_crossings():
    t = np.arange(0.5, 20.5)
    y = np.r_[np.zeros(5), np.full(5, 10.0), np.zeros(3), np.full(7, 10.0)]  # crosses, recovers, crosses again
    assert db4.first_crossing(t, y, 5.0, after_h=0.0, k=3) == pytest.approx(t[6])
    assert db4.first_crossing(t, y, 5.0, after_h=12.0, k=3) == pytest.approx(t[14])
    assert db4.permanent_crossing(t, y, 5.0, k=3) == pytest.approx(t[14])
    assert db4.first_crossing(t, y, 50.0, after_h=0.0) == np.inf
    assert db4.permanent_crossing(t, np.r_[y[:-1], 0.0], 5.0, k=1) == np.inf


def test_phm_score_matches_wang_2020():
    for name, pred in db4.WANG_PREDICTED_RUL_H.items():
        assert db4.phm_score(db4.WANG_ACTUAL_RUL_H, pred) == pytest.approx(db4.WANG_SCORES[name], abs=5e-5)
    a = db4.phm_accuracy([100.0, 100.0, 100.0, 100.0], [105.0, 80.0, np.inf, 100.0])["accuracy"].to_numpy()
    assert a == pytest.approx([0.5, 0.5, 0.0, 1.0])  # 5 % late = 0.5, 20 % early = 0.5, never = 0


def test_predicted_rul_linear_and_already_reached():
    t = np.arange(0.0, 100.0)
    y = 0.5 * t  # 0.5 mV/h
    m = db1_rul.LinearTrend()
    r = db4.predicted_rul(m, t, y, t0=99.0, thr_mV=[60.0, 49.0, 1e6], max_h=500.0)
    assert r[0] == pytest.approx(21.0, abs=1.0) and r[1] == 0.0 and r[2] == np.inf


def test_fc1_template_recovers_time_scale():
    # smooth template: the 25 h median leaves it unchanged, so a and c come back exactly
    t1 = np.arange(0.5, 1000.5)
    y1 = 0.05 * t1 + 2e-5 * t1**2
    t2 = np.arange(0.5, 400.5)
    y2 = 5.0 + 0.05 * (2.0 * t2) + 2e-5 * (2.0 * t2) ** 2
    m = db4.FC1Template(t1, y1).fit(t2, y2)
    assert m.a == pytest.approx(2.0, abs=0.02) and m.c == pytest.approx(5.0, abs=0.1)
    q = m.predict([450.0, 600.0])  # 600 h x 2 is past FC1's end: continued with its tail slope
    assert q[0, 3] == pytest.approx(5.0 + 0.05 * 900.0 + 2e-5 * 900.0**2, abs=0.5) and np.isfinite(q[1, 3])


def test_same_hour_rul_leak_reads_the_future():
    t = np.arange(0.5, 900.5)
    cells = 0.66 - 1e-5 * t  # each cell loses 10 uV/h
    h = pd.DataFrame({"time_h": t, **{c: cells for c in db4.CELL_COLS}, "I": 70.0})
    h["Ucells"] = h[list(db4.CELL_COLS)].sum(axis=1)
    h["Pcells"] = h["Ucells"] * h["I"]
    thr = db4.threshold_levels(h, (2.0,))
    truth = db4.first_crossing(t, db4.loss_series(h, "Pcells", mask_h=0.0)["dv_mV"].to_numpy(), thr[0]) - 550.0
    got = db4.same_hour_rul(h[h["time_h"] <= 550], h, list(db4.CELL_COLS), thr)
    assert got[0] == pytest.approx(truth, abs=2.0)


def test_wrong_vs_right_rows_and_shapes():
    rng = np.random.default_rng(0)
    t = np.arange(0.5, 900.5)
    base = 0.66 - 2e-5 * t + 0.002 * np.sin(t / 40.0)
    h = pd.DataFrame({"time_h": t, "I": 70.0, "J": 0.7})
    for c in db4.CELL_COLS:
        h[c] = base + rng.normal(0, 3e-4, t.size)
    for c in db4.OPERATING_COLS:
        h[c] = rng.normal(50, 1, t.size)
    h["Ucells"] = h[list(db4.CELL_COLS)].sum(axis=1)
    h["Utot"] = h["Ucells"]
    out = db4.wrong_vs_right(h, "Ucells", split_h=550.0, horizon_h=100.0)
    assert len(out) == 9 and out["setting"].iloc[0].startswith("right")
    leak = out.set_index("setting").loc["cell voltages of the target hour, linear model"]
    right = out.set_index("setting").iloc[0]
    assert leak["model_mae_mV"] < 0.5 * right["model_mae_mV"]
