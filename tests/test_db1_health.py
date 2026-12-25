"""Tests of the DB1 cleaning rules and health indicators on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db1, db1_health as dh


def _spectrum(loop, step, re0, technique=3, freqs=None, t0=1.0, j=1.0):
    freqs = np.logspace(4, 2, 12) if freqs is None else np.asarray(freqs)
    # inductive tail at high frequency, crossing between points 3 and 4
    im = np.linspace(-0.003, 0.008, len(freqs))
    re = re0 + 0.01 * np.linspace(0, 1, len(freqs))
    rows = [[t0 + i / 3600, j, 1.8, f, r, m, 80.0, technique, loop, 2, step]
            for i, (f, r, m) in enumerate(zip(freqs, re, im))]
    return pd.DataFrame(rows, columns=db1.COLUMNS)


def test_vectorised_hfr_matches_single_spectrum_rule():
    parts = [_spectrum(1, 59, 0.03), _spectrum(2, 1, 0.04, t0=2.0), _spectrum(3, 1, 0.05, technique=2, t0=3.0)]
    df = pd.concat(parts, ignore_index=True)
    out = db1.hfr_from_eis(df, techniques=(2, 3))
    assert len(out) == 3
    for p in parts:
        g = p.sort_values("freq_Hz", ascending=False)
        ref, _ = db1.hf_intercept(g["re_ohm"], g["minus_im_ohm"])
        got = out[(out["loop"] == p["loop"].iloc[0])]["hfr_ohm"].iloc[0]
        assert got == pytest.approx(ref)
    pol = out[out["technique"] == 3].set_index("loop")["j_set"]
    assert pol.loc[1] == pytest.approx(3.0) and pol.loc[2] == pytest.approx(0.01)
    assert np.isnan(out[out["technique"] == 2]["j_set"]).all()


def test_drop_edge_rows_removes_out_of_sequence_first_row():
    s = _spectrum(1, 1, 0.03, t0=1.001)
    stale = s.iloc[[-1]].assign(time_h=1.0, freq_Hz=50.0)  # previous step's last point
    s = pd.concat([stale, s], ignore_index=True)
    kept = db1.drop_edge_rows(s, ["loop", "technique", "cycle", "step"])
    assert len(kept) == len(s) - 1
    assert kept["freq_Hz"].iloc[0] == pytest.approx(1e4)


def test_interruptions_and_recovery_mask():
    gaps = pd.DataFrame({"start_h": [100.0, 2344.4], "end_h": [100.5, 2346.7], "gap_h": [0.5, 2.3]})
    intr = dh.interruptions(gaps, min_gap_h=1.0)
    assert (intr["source"] == "data gap").sum() == 1
    assert intr["source"].str.contains("pump").any()  # 5609 h event left no gap here
    m = dh.recovery_mask([2345.0, 2350.0, 2356.0], intr, recovery_h=8)
    assert m.tolist() == [True, True, False]


def test_fit_curve_recovers_tafel_and_j0():
    j = np.array(db1.POL_CURRENTS)
    T = 80.0
    er = float(dh.e_rev(T))
    b, j0, r = 0.045, 1e-7, 0.12  # V/dec, A/cm2, Ohm cm2
    v = er + b * np.log10(j / j0) + r * j + 0.005 * j**2
    f = dh.fit_curve(j, v, np.full_like(j, r), T)
    assert f["tafel_mV_dec"] == pytest.approx(45.0, rel=0.02)
    assert np.log10(f["j0_A_cm2"]) == pytest.approx(-7, abs=0.1)
    assert f["eta_ohm_3_mV"] == pytest.approx(360.0)
    assert f["eta_rest_3_mV"] == pytest.approx(45.0, abs=3)


def test_within_group_slope_ignores_between_group_offsets():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(50), 20)
    x = 80 + rng.normal(0, 1, g.size)
    y = 3.0 - 0.1 * g / 50 + 0.02 * (x - 80) + rng.normal(0, 1e-4, g.size)
    assert dh.within_group_slope(y, x, g) == pytest.approx(0.02, rel=0.02)


def test_piecewise_linear_finds_the_knee():
    t = np.arange(0, 20000, 50.0)
    y = 1.9 + 5e-6 * t + 20e-6 * np.clip(t - 12000, 0, None)
    fit = dh.piecewise_linear(t, y + np.random.default_rng(0).normal(0, 2e-4, t.size), max_breaks=3)
    assert len(fit["breaks_h"]) >= 1
    assert min(abs(b - 12000) for b in fit["breaks_h"]) < 300
    assert fit["slopes"][0] * 1e6 == pytest.approx(5, abs=0.5)


def test_reversible_split_start_minus_end():
    rows = []
    for lp in range(1, 4):
        for c in range(20):
            rows.append({"loop": lp, "cycle": c, "time_h": lp * 50 + c, "j_80": 3.5 - 0.01 * lp - 0.002 * c,
                         "use": True})
    out = dh.reversible_split(pd.DataFrame(rows))
    assert len(out) == 3
    assert out["reversible"].iloc[0] == pytest.approx(0.002 * 17)


def test_endpoint_rate():
    t = np.arange(0, 6001, 10.0)
    assert dh.endpoint_rate_uV_h(t, 1.9 + 7e-6 * t, 150, 5000) == pytest.approx(7.0)


def test_style_uses_one_font(tmp_path):
    import matplotlib.pyplot as plt
    from hydrogen_ml import style

    style.apply(strict=False)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="x")
    ax.set_xlabel(r"j (A cm$^{-2}$)")
    ax.legend()
    style.panel_label(ax, "a")
    paths = style.save(fig, "t", folder=tmp_path)
    assert all(p.exists() for p in paths)
    assert len(style.used_fonts(fig)) == 1
    plt.close(fig)


def test_trailing_median_is_causal():
    t = np.arange(0, 100, 1.0)
    y = np.where(t >= 50, 10.0, 0.0)
    m = dh.trailing_median(t, y, window_h=10, min_points=1)
    assert m[49] == 0.0  # the step at t = 50 is not seen before it happens
    assert m[60] == 10.0


def test_temperature_flag_catches_drop_but_not_slow_drift():
    t = np.arange(0, 3000, 1.0)
    temp = 80 - 4 * t / 3000  # slow drift of 4 K
    temp[1500:1510] = 60  # heater failure
    tab = pd.DataFrame({"time_h": t, "temp_C": temp})
    out = dh.add_flags(tab, pd.DataFrame({"start_h": [], "end_h": []}), tol_C=3, temp_window_h=500)
    assert out["flag_temp"].iloc[1500:1510].all()
    assert out["flag_temp"].iloc[600:1490].sum() == 0
    assert not out["flag_temp"].iloc[2000:].any()


def test_short_term_slope_uses_sudden_changes():
    rng = np.random.default_rng(2)
    t = np.arange(0, 5000, 1.0)
    temp = 80 + rng.normal(0, 0.2, t.size)
    for a in (800, 2100, 3900):
        temp[a:a + 6] -= 8  # heater failures
    y = 3.6 - 5e-5 * t + 0.015 * (temp - 80) + rng.normal(0, 1e-3, t.size)
    r = dh.short_term_slope(t, y, temp, window_h=100)
    assert r["slope"] == pytest.approx(0.015, rel=0.05)


def test_full_width_figure_fits_text_width(tmp_path):
    import matplotlib.pyplot as plt
    from hydrogen_ml import style

    style.apply(strict=False)
    fig = style.figure("full", 60)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], "o-")
    ax.set_xlabel("Time (h)")
    style.panel_label(ax, "a")
    w_mm, _ = style.printed_size_mm(fig)
    assert w_mm <= 117.5  # full text width, 117 mm
    paths = style.save(fig, "w", folder=tmp_path)
    eps = [p for p in paths if p.suffix == ".eps"][0].read_bytes()
    assert b"FontType 3" not in eps  # no Type 3 fonts
    eps_path = [p for p in paths if p.suffix == ".eps"][0]
    assert style.eps_glyph_problems(eps_path) == []  # every character drawn exists in the embedded font
    plt.close(fig)


def test_fix_eps_text_renames_glyph_index_names(tmp_path, monkeypatch):
    # Times New Roman on Windows has no glyph names: matplotlib writes /uni<glyph index>,
    # the embedded subset font calls the same glyph /zero, so the text would not print.
    from hydrogen_ml import style

    eps = tmp_path / "t.eps"
    eps.write_text("/FontName /Fake-0 def\n/CharStrings 3 dict dup begin\n/.notdef 0 def\n/space 1 def\n"
                   "/zero 2 def\nend readonly def\n/Fake-0 8.000 selectfont\n"
                   "0 0 m /uni00000013 glyphshow\n5 0 m /space glyphshow\n")
    order = [".notdef"] + [f"g{i}" for i in range(1, 19)] + ["zero"]  # glyph index 19 (0x13) = zero
    monkeypatch.setattr(style, "_glyph_order", lambda ps_name: tuple(order))
    assert style.eps_glyph_problems(eps) == ["Fake-0: /uni00000013"]
    assert style.fix_eps_text(eps) == 1
    assert style.eps_glyph_problems(eps) == []
    assert "0 0 m /zero glyphshow" in eps.read_text()


def test_loss_breakdown_takes_the_median_of_the_right_curves():
    t = np.arange(0.0, 2000.0, 50.0)
    c = pd.DataFrame({"time_h": t, "technique": 3, "cycle": 2, "use": True, "V_3": 1.9 + t * 1e-5, "e_rev_V": 1.18,
                      "eta_kin_3_mV": 360 + t * 1e-3, "eta_ohm_3_mV": 350.0, "eta_rest_3_mV": 10.0,
                      "tafel_mV_dec": 60.0, "HFR_3_mohm_cm2": 117.0})
    other = c.assign(technique=1, eta_kin_3_mV=999.0)
    masked = c.assign(use=False, eta_kin_3_mV=-999.0)
    b = dh.loss_breakdown(pd.concat([c, other, masked]), (500, 1500), half_window_h=100)
    assert b["n_curves"].tolist() == [5, 5]
    assert b["kinetic_mV"].tolist() == pytest.approx([360.5, 361.5])
    assert (b["ohmic_mV"] == 350.0).all()


def test_curve_indicators_give_the_resistance_per_area():
    j = np.array([0.01, 0.02, 0.05, 0.1, 1.0, 2.0, 3.0])
    keys = {"loop": 1, "technique": 3, "cycle": 2}
    hfr = 0.030  # Ohm for the whole cell, 4 cm2
    v = 1.45 + 0.05 * np.log10(j / 0.01) + hfr * db1.CELL_AREA_CM2 * j
    pol = pd.DataFrame({**keys, "j_set": j, "voltage_V": v, "temp_C": 80.0})
    geis = pd.DataFrame({**keys, "j_set": j[:-1], "hfr_ohm": hfr})  # none at 3 A/cm2: the median of the curve is used
    out = dh.curve_indicators(pol, geis, pd.DataFrame([{**keys, "time_h": 5.0}])).iloc[0]
    assert out["HFR_1_mohm_cm2"] == pytest.approx(120.0) and out["HFR_3_mohm_cm2"] == pytest.approx(120.0)
    assert out["tafel_mV_dec"] == pytest.approx(50.0) and out["eta_rest_3_mV"] == pytest.approx(0.0, abs=1e-6)
    assert out["eta_ohm_3_mV"] == pytest.approx(360.0)


def test_temperature_corrected_moves_to_the_reference_temperature():
    # the voltage falls by 1 mV/K: a point taken 2 K above the reference reads 2 mV too low
    y = dh.temperature_corrected([1.900, 1.898], [80.0, 82.0], slope=-0.001, t_ref=80.0)
    assert y == pytest.approx([1.900, 1.900])
    assert dh.temperature_corrected([1.9], [82.0], slope=np.nan, t_ref=80.0) == pytest.approx([1.9])


def test_clean_holds_leaves_out_recovery_temperature_and_duration():
    n = 200
    hold = pd.DataFrame({"time_h": 200.0 + np.arange(n), "temp_C": 80.0, "hold_min": 60.0, "n_points": 100})
    hold.loc[100, "temp_C"] = 60.0  # heater failure
    hold.loc[120, "hold_min"] = 20.0  # hold cut short
    hold.loc[140, "n_points"] = 50  # half of the points missing
    intr = pd.DataFrame({"start_h": [250.0], "end_h": [252.0]})
    h = dh.clean_holds(hold, intr, recovery_h=8.0)
    out = set(h.loc[~h["use"], "time_h"] - 200.0)
    assert out - {0.0, 1.0, 2.0, 3.0} == {float(k) for k in range(50, 61)} | {100.0, 120.0, 140.0}
