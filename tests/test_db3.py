"""Tests of the DB3 (RWTH PEM fuel-cell stacks) readers, polarisation-curve indicators and impedance fits, on
synthetic files only."""

import numpy as np
import pandas as pd
import pytest

from hydrogen_ml import db3

PC_UNITS = ["A/cm^2", "mV", "mV", "mV", "mV", "mV", "mV", "mV"]
EIS_HEADER = ["Number", "Frequency / Hz", "Z_Re / Ohm", "Z_Im / Ohm", "Sign", "Time / s", "Voltage / V",
              "Current / A/cm^2"]
# R0, then (R, log10 Q, n) for three arcs with time constants ~1e-4, 1e-3 and 1e-1 s (Ohm)
TRUE_P = np.array([3.0e-4, 1.0e-4, -0.4, 0.95, 4.0e-4, 0.3, 0.85, 1.5e-3, 1.9, 0.9])


def pc_frame(offset_mV=0.0, hyst_mV=10.0):
    """41-point curve: 1.6 A/cm2 down to 0.0037 and back up; voltage = 900 - 250 j (mV), the down branch
    hyst_mV above the up branch."""
    down = np.geomspace(1.6, 0.0037, 21)
    j = np.r_[down, down[-2::-1]]
    up = np.r_[np.zeros(21), np.ones(20)]
    v = 900.0 - 250.0 * j + offset_mV + hyst_mV * (1 - up)
    cols = {c: v + k for k, c in enumerate(db3.PC_COLUMNS[1:])}
    return pd.DataFrame({"Cmon_Current": j, **cols})


def write_pc(path, df):
    rows = [["x"] * 8, db3.PC_COLUMNS, PC_UNITS] + df[db3.PC_COLUMNS].values.tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


def spectrum(p=TRUE_P):
    """Up-sweep 107 Hz -> 50 kHz, then down to 0.1 Hz, as in the files; quality 0.5 above 5 kHz."""
    f = np.r_[np.geomspace(107.1, 5e4, 28), np.geomspace(5e4, 0.1, 48)[1:]]
    z = db3.ecm_impedance(p, 2 * np.pi * f)
    q = np.where(f > 5000, 0.5, 0.99)
    return pd.DataFrame({"Number": np.arange(1, f.size + 1), "Frequency / Hz": f, "Z_Re / Ohm": z.real,
                         "Z_Im / Ohm": z.imag, "Sign": q, "Time / s": np.arange(f.size) * 2.0,
                         "Voltage / V": -17.8, "Current / A/cm^2": 0.306})


def write_eis(path, n_sheets=9, header=EIS_HEADER):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as xw:
        for k in range(n_sheets):
            d = spectrum()
            d.columns = header
            d.to_excel(xw, sheet_name=f"Sheet{k + 1}", index=False)


def test_read_pc_columns_and_branches(tmp_path):
    p = tmp_path / "RealAgeing_PC_58Cycles_1.xlsx"
    write_pc(p, pc_frame())
    df = db3.read_pc(p)
    assert len(df) == 41
    assert list(df.columns[:8]) == ["j_A_cm2", "cell_1", "cell_10", "cell_15", "cell_24", "min_cell", "avg_cell",
                                    "max_cell"]
    assert (df["branch"] == "down").sum() == 20 and (df["branch"] == "low").sum() == 1
    assert (df["branch"] == "up").sum() == 20
    assert df.loc[df["branch"] == "low", "j_A_cm2"].iloc[0] == pytest.approx(0.0037)


def test_read_pc_rejects_wrong_header(tmp_path):
    p = tmp_path / "bad.xlsx"
    df = pc_frame()
    df.columns = ["Current"] + db3.PC_COLUMNS[1:]
    rows = [["x"] * 8, list(df.columns), PC_UNITS] + df.values.tolist()
    pd.DataFrame(rows).to_excel(p, header=False, index=False)
    with pytest.raises(ValueError):
        db3.read_pc(p)


def test_pc_at_mean_of_branches_hysteresis_and_range(tmp_path):
    p = tmp_path / "pc.xlsx"
    write_pc(p, pc_frame(hyst_mV=10.0))
    df = db3.read_pc(p)
    v, h = db3.pc_at(df, "cell_1", 1.0)
    # down branch 900-250+10 = 660 at 1.0, up branch 650 (the lowest point is shared and on the down branch)
    assert v == pytest.approx(655.0, abs=0.5)
    assert h == pytest.approx(10.0, abs=0.5)
    assert np.isnan(db3.pc_at(df, "cell_1", 2.0)[0])


def test_rate_uv_h_and_hours():
    assert db3.cycles_to_hours(528) == pytest.approx(173.51, abs=0.01)
    # -20 mV over 100 cycles = 32.86 h -> -608.6 uV/h
    assert db3.rate_uV_h(700.0, 680.0, 100, 200) == pytest.approx(-20e3 / (100 * 1183 / 3600), rel=1e-9)


def test_list_files_parses_names(tmp_path):
    root = tmp_path / "DataSet"
    write_pc(root / "Stack1" / "PolCurves" / "RealAgeing_PC_0_BreakIn_1.xlsx", pc_frame())
    write_pc(root / "Stack2" / "PolCurves" / "RealAgeing_PC_449Cycles_1.xlsx", pc_frame())
    for rel in ("Stack1/EIS/0_AfterBreakIn/Real_Ageing_EIS-3B-0_7.xlsx", "Stack2/EIS/120Cycles/Real_Ageing_EIS-1-0_3.xlsx",
                "Stack1/EIS/528Cycles/Real_Ageing_EIS-1A-1_0.xlsx"):
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    files = db3.list_files(root).set_index("file")
    assert len(files) == 5
    assert files.loc["Stack1/PolCurves/RealAgeing_PC_0_BreakIn_1.xlsx", "cycles"] == 0
    assert files.loc["Stack2/PolCurves/RealAgeing_PC_449Cycles_1.xlsx", "stack"] == 2
    e = files.loc["Stack1/EIS/0_AfterBreakIn/Real_Ageing_EIS-3B-0_7.xlsx"]
    assert (e["kind"], e["stack"], e["cycles"], e["ref"], e["j_A_cm2"]) == ("EIS", 1, 0, "3B", 0.7)
    e = files.loc["Stack1/EIS/528Cycles/Real_Ageing_EIS-1A-1_0.xlsx"]
    assert (e["cycles"], e["ref"], e["j_A_cm2"]) == (528, "1A", 1.0)
    assert files.loc["Stack2/EIS/120Cycles/Real_Ageing_EIS-1-0_3.xlsx", "cycles"] == 120


def test_read_eis_labels_and_checks(tmp_path):
    p = tmp_path / "e.xlsx"
    write_eis(p)
    out = db3.read_eis(p)
    assert list(out) == list(db3.EIS_SHEETS)
    assert list(out[24].columns) == ["f_Hz", "zre_ohm", "zim_ohm", "quality", "t_s", "V", "j_A_cm2"]
    write_eis(tmp_path / "few.xlsx", n_sheets=8)
    with pytest.raises(ValueError):
        db3.read_eis(tmp_path / "few.xlsx")
    bad = list(EIS_HEADER)
    bad[2] = "Z' / mOhm"
    write_eis(tmp_path / "bad.xlsx", header=bad)
    with pytest.raises(ValueError):
        db3.read_eis(tmp_path / "bad.xlsx")


def test_descending_branch_and_points():
    d = spectrum().iloc[:, 1:8]
    d.columns = ["f_Hz", "zre_ohm", "zim_ohm", "quality", "t_s", "V", "j_A_cm2"]
    b = db3.descending_branch(d)
    assert b["f_Hz"].iloc[0] == pytest.approx(5e4) and b["f_Hz"].iloc[-1] == pytest.approx(0.1)
    assert np.all(np.diff(b["f_Hz"]) < 0)
    pts = db3.eis_points(d)
    assert pts["f_Hz"].max() <= 5000 and (pts["quality"] >= 0.9).all()


def test_fit_ecm_recovers_known_circuit():
    f = np.geomspace(5000, 0.1, 47)
    z = db3.ecm_impedance(TRUE_P, 2 * np.pi * f)
    z = z * (1 + np.random.default_rng(1).normal(0, 0.002, f.size))
    r = db3.fit_ecm(f, z * 1e3, starts=16, seed=0)  # in mOhm
    assert r["rms_rel"] < 0.01
    assert r["R0"] == pytest.approx(0.30, rel=0.03)
    assert r["R_mt"] == pytest.approx(1.5, rel=0.03)
    assert r["tau_A_s"] < r["tau_C_s"] < r["tau_mt_s"]
    assert r["R_A"] + r["R_C"] == pytest.approx(0.5, rel=0.05)


def test_hfr_intercept_linear_extrapolation():
    d = pd.DataFrame({"f_Hz": [4000.0, 3000.0, 2000.0], "zre_ohm": [0.0010, 0.0012, 0.0014],
                      "zim_ohm": [-0.0001, -0.0002, -0.0003], "quality": 0.99, "t_s": 0, "V": -1, "j_A_cm2": 0.3})
    # -Z_im 0.1 -> 0.2 mOhm while Z_re 1.0 -> 1.2 mOhm: zero crossing at 1.0 - 0.1 * 2 = 0.8 mOhm
    assert db3.hfr_intercept(d) == pytest.approx(0.0008, rel=1e-9)
    assert np.isnan(db3.hfr_intercept(d.iloc[:1]))


def test_fit_file_units_and_sheets(tmp_path):
    p = tmp_path / "e.xlsx"
    write_eis(p)
    rows = db3.fit_file(p, sheets=("stack", 24), starts=6)
    assert [r["sheet"] for r in rows] == ["stack", "24"]
    assert rows[1]["R0"] == pytest.approx(0.30, rel=0.03)  # mOhm
    assert rows[1]["j_measured_A_cm2"] == pytest.approx(0.306)


def test_area_from_paper_ratio():
    rows = []
    for (st, j), cells in db3.PAPER_RMT.items():
        for c, (p_bol, p_eot) in cells.items():
            rows.append({"stack": st, "j_A_cm2": j, "sheet": str(c), "cycles": db3.BOL_CYCLES[st][c],
                         "R_mt": p_bol / 200.0})
            rows.append({"stack": st, "j_A_cm2": j, "sheet": str(c), "cycles": db3.EOT_CYCLES[st],
                         "R_mt": p_eot / 200.0})
    a = db3.area_from_paper(pd.DataFrame(rows))
    assert len(a) == 48
    assert a["ratio_cm2"].to_numpy() == pytest.approx(200.0)
    miss = db3.area_from_paper(pd.DataFrame(rows[2:]))
    assert miss["ours_mohm"].isna().sum() == 2


def test_list_files_says_when_the_folder_is_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        db3.list_files(tmp_path)


def test_pc_table_says_when_the_folder_is_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        db3.pc_table(tmp_path)
