"""DB4 on small synthetic data: reader traps, plateaus, health series, forecasts, same-moment leak."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db4 as D


def _csv(n=400, t0="2025-01-27 12:00:00", load0=999.0, first_col_missing=None, extra=None, seed=0):
    """A log of n seconds: 157 A, then 504 A from row 150, bench counter with a thousands comma above 1,000 h."""
    rng = np.random.default_rng(seed)
    time = pd.date_range(t0, periods=n, freq="s")
    set_A = np.where(np.arange(n) < 150, 157.0, 504.0)
    load = load0 + np.arange(n) / 3600
    cols = {}
    for long, short in D.COLUMNS.items():
        cols[long] = np.round(rng.normal(50, 1, n), 3).astype(str)
    cols["DateTime"] = time.strftime("%Y-%m-%d %H:%M:%S.005")
    cols["OpHrs [h]"] = [f"{x:,.4f}" for x in load + 0.95]
    cols["OpHrs2 [h]"] = [f"{x:.5f}" for x in load]
    cols["I.S.set [A]"] = set_A.astype(str)
    cols["I.S.act [A]"] = (set_A + 0.1).astype(str)
    for i in range(1, 12):
        cols[f"U{i} [V]"] = np.full(n, "-0.024" if i == 6 else str(0.60 - 0.001 * i))
    if first_col_missing:
        cols.pop(first_col_missing)
    if extra:
        cols[extra] = np.full(n, "1")
    return "\ufeff" + pd.DataFrame(cols).to_csv(sep=";", index=False)


@pytest.fixture
def archive(tmp_path):
    p = tmp_path / "Loadcycle_data.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("Loadcycle_data/Loadcycle_101-112.csv", _csv(load0=1200.0, first_col_missing="F.Si.CL [l/min]", extra="CalHrs"))
        z.writestr("Loadcycle_data/Loadcycle_0-14.csv", _csv(load0=999.0))
        z.writestr("Loadcycle_data/readme.txt", "x")
    return p


def _health(n=160, seed=0, noise=0.3):
    """Cells that lose voltage as a logarithm of the hours, each at its own rate, plus common and own noise."""
    rng = np.random.default_rng(seed)
    t = np.linspace(80, 2200, n)
    common = rng.normal(0, noise, n)
    d = {"time_h": t, "regime": 0}
    for i, c in enumerate(D.CELLS):
        d[c] = 640 - (7 + 0.2 * i) * np.log(t) + common + rng.normal(0, noise, n)
    h = pd.DataFrame(d)
    for c in D.OPERATING:
        h[c] = rng.normal(0, 1, n)
    h[D.BOARD] = -24.0
    h["Ucell"] = h[list(D.CELLS)].mean(axis=1)
    h["dv_mV"] = h["Ucell"].iloc[: D.BASE_POINTS].mean() - h["Ucell"]
    return h


def test_files_come_in_cycle_order(archive):
    f = D.list_files(archive)
    assert f["cycle_first"].tolist() == [0, 101]
    assert f["cycle_last"].tolist() == [14, 112]


def test_header_has_no_byte_order_mark(archive):
    assert D.read_header(archive, "Loadcycle_data/Loadcycle_0-14.csv")[0] == "DateTime"


def test_thousands_comma_is_read(archive):
    d = D.read_file(archive, "Loadcycle_data/Loadcycle_0-14.csv")
    assert len(d) == 400
    assert d["bench_h"].iloc[0] == pytest.approx(999.95)
    assert d["bench_h"].iloc[-1] == pytest.approx(999.95 + 399 / 3600, abs=1e-4)  # written "1,000.0608"
    assert d["bench_h"].notna().all()


def test_a_missing_column_is_nan_and_an_extra_one_is_ignored(archive):
    d = D.read_file(archive, "Loadcycle_data/Loadcycle_101-112.csv")
    assert d["flow_cool"].isna().all()
    assert d["U1"].notna().all()
    assert "CalHrs" not in d.columns


def test_the_board_is_not_a_cell(archive):
    d = D.read_file(archive, "Loadcycle_data/Loadcycle_0-14.csv")
    assert D.BOARD == "U6" and D.BOARD not in D.CELLS and len(D.CELLS) == 10
    assert d["U6"].iloc[0] == pytest.approx(-0.024)


def test_operating_signals_hold_no_voltage_and_no_clock():
    assert not [c for c in D.OPERATING if c.startswith("U") or c in ("time", "bench_h", "load_h", "set_A", "I_A")]
    assert D.OPERATING[0] == "stoich_a"


def test_inventory_counts_gaps_and_false_hours(archive):
    d = D.read_file(archive, "Loadcycle_data/Loadcycle_0-14.csv")
    d.loc[200:, "time"] += pd.Timedelta(hours=2)
    d.loc[10:12, "bench_h"] = 85715.0
    r = D.inventory_row(d)
    assert r["rows"] == 400 and r["median_step_s"] == 1.0
    assert r["gaps_over_60s"] == 1 and r["gap_h"] == pytest.approx(2, abs=1e-3)
    assert r["bench_h_false"] == 3
    assert r["rows_at_504A"] == 250


def test_plateaus_cut_at_set_point_and_gap_and_drop_the_first_minute(archive):
    d = D.read_file(archive, "Loadcycle_data/Loadcycle_0-14.csv")
    p = D.plateaus(d)
    assert p["set_A"].tolist() == [157.0, 504.0]
    assert p["n"].tolist() == [90, 190]
    d.loc[250:, "time"] += pd.Timedelta(seconds=30)
    assert D.plateaus(d)["n"].tolist() == [90, 40, 90]


def test_plateaus_leave_out_current_off_and_ramps(archive):
    d = D.read_file(archive, "Loadcycle_data/Loadcycle_0-14.csv")
    d.loc[:149, ["set_A", "I_A"]] = 0.0
    d.loc[300:, "I_A"] = 480.0
    p = D.plateaus(d)
    assert p["set_A"].tolist() == [504.0] and p["n"].tolist() == [90]


def test_build_plateaus_reads_every_file(archive):
    p, inv = D.build_plateaus(archive, log=None)
    assert p["cycles"].unique().tolist() == ["0-14", "101-112"]
    assert inv["missing"].tolist() == ["", "F.Si.CL [l/min]"]


def test_health_uses_ten_cells_and_counts_loss_upwards():
    n = 40
    p = pd.DataFrame({"set_A": 504.0, "n": 100, "load_h": np.arange(n) * 12.0 + 6})
    for c in D.CELLS:
        p[c] = 0.6 - 1e-4 * np.arange(n)
    p[D.BOARD] = -0.024
    h = D.health(pd.concat([p, p.assign(set_A=157.0, U1=9.0)]))
    assert len(h) == n
    assert h["Ucell"].iloc[0] == pytest.approx(600.0)
    assert h["dv_mV"].iloc[-1] == pytest.approx(0.1 * (n - 1) - 0.2)
    assert D.slope_uV_h(h) == pytest.approx(0.1 / 12 * 1000)


def test_log_law_recovers_its_own_curve():
    t = np.linspace(80, 1000, 60)
    m = D.LogLaw().fit(t, 3 + 5 * np.log(t))
    assert m.predict([2000.0])[0, 3] == pytest.approx(3 + 5 * np.log(2000.0))


def test_forecasts_see_only_the_past():
    h = _health()
    a = D.split_errors(h, 1000.0)
    tr = h["time_h"] < 1000
    m = D.LogLaw().fit(h.loc[tr, "time_h"].to_numpy(), h.loc[tr, "dv_mV"].to_numpy())
    changed = h.copy()
    changed.loc[~tr, "dv_mV"] += 50.0
    b = D.split_errors(changed, 1000.0)
    m2 = D.LogLaw().fit(changed.loc[tr, "time_h"].to_numpy(), changed.loc[tr, "dv_mV"].to_numpy())
    assert np.allclose(m.beta, m2.beta)
    assert a["mae_mV"].notna().all()
    assert (b["mae_mV"] > a["mae_mV"]).all()


def test_log_law_beats_the_line_on_a_logarithmic_ageing():
    e = D.split_errors(_health(), 1000.0).set_index("model")["mae_mV"]
    assert e["log law"] < 1.0 < e["linear"]
    assert e["log law"] < e["persistence"]


def test_rolling_has_every_model_at_every_origin():
    fc = D.rolling(_health(80))
    assert fc["model"].nunique() == 5
    assert fc.groupby("model").size().nunique() == 1
    assert set(fc["horizon_h"]) == set(D.HORIZONS_H)


def test_same_moment_cell_voltages_give_the_target_away():
    r = D.same_moment(_health()).set_index("inputs")["mae_mV"]
    assert r["ten cell voltages of the same moment"] < 1e-6
    assert r["nine other cells of the same moment"] > 0.1


def test_random_split_looks_better_than_a_split_in_time():
    r = D.random_against_time(_health(100, noise=0.05), repeats=2)
    assert r["random_mae_mV"] < r["time_mae_mV"]
