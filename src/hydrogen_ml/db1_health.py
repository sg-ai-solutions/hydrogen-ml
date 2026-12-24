"""DB1 cleaning and health indicators.

Rules, each with its parameter so that a caller can show how much it changes the result:
1. Sensor glitches: temperature outside a physical range, negative cell voltage under load.
2. Interruptions: every data gap longer than `min_gap_h` and every documented event without a
   gap; a recovery window of `recovery_h` hours after each is masked (8 h in Pape et al. 2025).
3. Off-temperature operation: points more than `tol_C` from the trailing median temperature of
   the same signal over `temp_window_h` hours. The DB1 sensor reads lower at low load (about
   74 C during the curves, about 80 C during the 2 V holds) and the operating temperature drifts
   by a few kelvin between periods, so a single nominal value would remove whole periods; the
   trailing rule removes sudden drops (heater failures) and keeps slow drifts, which are then
   corrected with a temperature coefficient.
4. Break-in: the first `break_in_h` hours (150 h, the begin of test in Stein et al. 2025) are
   kept but flagged, never forced into a monotone fit.
5. Regime: before / after the water-flow and channel change at 15,100 h.
Irregular holds (duration far from 60 min) and incomplete polarisation curves are left out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .db1 import CELL_AREA_CM2, POL_CURRENTS, REGIME_CHANGE_H, events_table, linear_rate_uV_h

BREAK_IN_H = 150.0
RECOVERY_H = 8.0
TEMP_RANGE_C = (5.0, 100.0)  # outside = sensor glitch
TEMP_TOL_C = 3.0
TEMP_WINDOW_H = 500.0
LONG_SPAN_H = 1.6  # curves with a longer wait before each EIS (about 263 s per step instead of 160 s)
FARADAY = 96485.0


# ------------------------------------------------------------------ cleaning rules


def glitch_counts(df: pd.DataFrame, temp_range=TEMP_RANGE_C) -> pd.DataFrame:
    """Rows with impossible values, by technique (EIS rows left out)."""
    d = df[df["freq_Hz"] == 0]
    t_bad = (d["temp_C"] < temp_range[0]) | (d["temp_C"] > temp_range[1])
    v_neg = d["voltage_V"] < 0
    loaded = d["j_A_cm2"] > 0
    out = pd.DataFrame({
        "rows": d.groupby("technique").size(),
        "temp_out_of_range": t_bad.groupby(d["technique"]).sum(),
        "negative_V": v_neg.groupby(d["technique"]).sum(),
        "negative_V_under_load": (v_neg & loaded).groupby(d["technique"]).sum(),
    })
    return out


def interruptions(gaps: pd.DataFrame, min_gap_h: float = 1.0) -> pd.DataFrame:
    """Data gaps over min_gap_h plus documented events that left no gap, as [start_h, end_h]."""
    g = gaps[gaps["gap_h"] > min_gap_h][["start_h", "end_h"]].copy()
    g["source"] = "data gap"
    ev = events_table()
    covered = []
    for r in ev.itertuples():
        hit = ((g["start_h"] <= r.end_h + 2) & (g["end_h"] >= r.time_h - 2)).any()
        covered.append(hit)
    lone = ev[~np.array(covered) & (ev["kind"] == "unplanned")]
    e = pd.DataFrame({"start_h": lone["time_h"].astype(float), "end_h": lone["end_h"].astype(float),
                      "source": "event without gap: " + lone["event"]})
    out = pd.concat([g, e], ignore_index=True).sort_values("start_h").reset_index(drop=True)
    return out


def recovery_mask(time_h, intr: pd.DataFrame, recovery_h: float = RECOVERY_H) -> np.ndarray:
    """True where a time falls inside an interruption or the recovery window after it."""
    t = np.asarray(time_h, float)
    m = np.zeros(len(t), bool)
    for a, b in zip(intr["start_h"], intr["end_h"]):
        m |= (t >= a) & (t <= b + recovery_h)
    return m


def nominal_temperature(tab: pd.DataFrame, before_h: float = 14102.0) -> float:
    """Median temperature of a table before the heater problems (doc event at 14,102 h); for reporting."""
    return float(tab.loc[tab["time_h"] < before_h, "temp_C"].median())


def trailing_median(time_h, y, window_h: float, min_points: int = 5) -> np.ndarray:
    """Median of y over the trailing window (t - window_h, t], causal (uses the past only)."""
    t = np.asarray(time_h, float)
    order = np.argsort(t, kind="stable")
    sr = pd.Series(np.asarray(y, float)[order], index=pd.to_timedelta(t[order], unit="h"))
    med = sr.rolling(pd.Timedelta(hours=window_h), min_periods=min_points).median().to_numpy()
    out = np.empty_like(med)
    out[order] = med
    return out


def add_flags(tab: pd.DataFrame, intr: pd.DataFrame, recovery_h: float = RECOVERY_H,
              tol_C: float = TEMP_TOL_C, temp_window_h: float = TEMP_WINDOW_H,
              temp_col: str = "temp_C") -> pd.DataFrame:
    """Common flags on any table with time_h and a temperature column."""
    out = tab.copy()
    out["flag_recovery"] = recovery_mask(out["time_h"], intr, recovery_h)
    temp = out[temp_col].where(out[temp_col].between(*TEMP_RANGE_C))
    out["temp_ref_C"] = trailing_median(out["time_h"], temp, temp_window_h)
    out["flag_temp"] = ~((out[temp_col] - out["temp_ref_C"]).abs() <= tol_C)
    out["break_in"] = out["time_h"] < BREAK_IN_H
    out["regime"] = np.where(out["time_h"] < REGIME_CHANGE_H, "before 15,100 h", "after 15,100 h")
    return out


def clean_holds(hold: pd.DataFrame, intr: pd.DataFrame, recovery_h: float = RECOVERY_H,
                tol_C: float = TEMP_TOL_C, hold_min=(55.0, 65.0)) -> pd.DataFrame:
    """Flags for the 2 V holds; `use` = keep for health indicators (break-in kept, flagged)."""
    h = add_flags(hold, intr, recovery_h, tol_C)
    h["flag_duration"] = (h["hold_min"] < hold_min[0]) | (h["hold_min"] > hold_min[1]) | (h["n_points"] < 0.8 * h["n_points"].median())
    h["use"] = ~(h["flag_recovery"] | h["flag_temp"] | h["flag_duration"])
    return h


def curve_table(pol: pd.DataFrame, intr: pd.DataFrame, recovery_h: float = RECOVERY_H,
                tol_C: float = TEMP_TOL_C, max_span_h: float = 4.0, long_span_h: float = LONG_SPAN_H) -> pd.DataFrame:
    """One row per polarisation curve: time, temperature, span, completeness and flags.

    `wait_variant` marks curves taken with the longer wait before each EIS (kept, flagged).
    """
    keys = ["loop", "technique", "cycle"]
    g = pol.groupby(keys, sort=False)
    c = g.agg(time_h=("time_h", "max"), t_first=("time_h", "min"), temp_C=("temp_C", "median"),
              n_points=("j_set", "size"), n_fallback=("window", lambda s: int((s != "in window").sum())))
    c["span_h"] = c["time_h"] - c["t_first"]
    c = c.drop(columns="t_first").reset_index()
    c = add_flags(c, intr, recovery_h, tol_C)
    c["flag_incomplete"] = (c["n_points"] != len(POL_CURRENTS)) | (c["n_fallback"] > 0)
    c["flag_span"] = c["span_h"] > max_span_h
    c["wait_variant"] = c["span_h"] > long_span_h
    c["use"] = ~(c["flag_recovery"] | c["flag_temp"] | c["flag_incomplete"] | c["flag_span"])
    return c.sort_values("time_h").reset_index(drop=True)


# ------------------------------------------------------------------ temperature correction


def within_group_slope(y, x, groups) -> float:
    """Pooled slope of y on x after removing each group's mean (within-loop effect of temperature)."""
    d = pd.DataFrame({"y": np.asarray(y, float), "x": np.asarray(x, float), "g": np.asarray(groups)})
    d = d.dropna()
    d["y"] -= d.groupby("g")["y"].transform("mean")
    d["x"] -= d.groupby("g")["x"].transform("mean")
    sxx = float((d["x"] ** 2).sum())
    return float((d["x"] * d["y"]).sum() / sxx) if sxx > 0 else np.nan


def short_term_slope(time_h, y, temp, window_h: float = 100.0, max_dev_C: float = 15.0) -> dict:
    """Temperature coefficient from short-term deviations: residuals of y and T from their trailing
    medians, regressed through the origin. Sudden temperature changes (heater failures) give the
    leverage; slow ageing and slow drifts stay in the medians."""
    t = np.asarray(time_h, float)
    y = np.asarray(y, float)
    T = np.asarray(temp, float)
    T = np.where((T >= TEMP_RANGE_C[0]) & (T <= TEMP_RANGE_C[1]), T, np.nan)
    ry = y - trailing_median(t, y, window_h)
    rT = T - trailing_median(t, T, window_h)
    ok = np.isfinite(ry) & np.isfinite(rT) & (np.abs(rT) <= max_dev_C)
    sxx = float(np.sum(rT[ok] ** 2))
    slope = float(np.sum(rT[ok] * ry[ok]) / sxx) if sxx > 0 else np.nan
    resid = ry[ok] - slope * rT[ok]
    se = float(np.sqrt(np.sum(resid ** 2) / max(1, ok.sum() - 1) / sxx)) if sxx > 0 else np.nan
    return {"slope": slope, "se": se, "n": int(ok.sum()), "n_dev_over_1C": int((np.abs(rT[ok]) > 1).sum())}


def temperature_corrected(y, temp, slope: float, t_ref: float):
    """y at the reference temperature, with a linear coefficient (no correction if it is not finite)."""
    if not np.isfinite(slope):
        return np.asarray(y, float).copy()
    return np.asarray(y, float) - slope * (np.asarray(temp, float) - t_ref)


# ------------------------------------------------------------------ polarisation-curve fit


def e_rev(temp_C) -> np.ndarray:
    """Reversible cell voltage of water electrolysis (liquid water, 1 bar), linear in T:
    1.229 V at 25 C, -0.9 mV/K (standard approximation)."""
    return 1.229 - 0.0009 * (np.asarray(temp_C, float) - 25.0)


def fit_curve(j, v, hfr_ohm_cm2, temp_C: float, tafel_range=(0.01, 0.1)) -> dict:
    """Fit one curve: V = E_rev + b log10(j / j0) + HFR j + eta_rest(j).

    1. iR-free voltage V - HFR(j) j, with HFR from the GEIS at each current.
    2. Tafel line fitted on the iR-free voltage at low current only (tafel_range, A/cm2).
    3. j0 from the Tafel line and E_rev(T). eta_rest = what is left at high current
       (mass transport and other losses), reported at 1 and 3 A/cm2.
    """
    j = np.asarray(j, float)
    v = np.asarray(v, float)
    r = np.asarray(hfr_ohm_cm2, float)
    v_irfree = v - r * j
    lo = (j >= tafel_range[0]) & (j <= tafel_range[1]) & np.isfinite(v_irfree)
    out = {"n_tafel": int(lo.sum())}
    if lo.sum() < 3:
        return out | {"tafel_mV_dec": np.nan, "j0_A_cm2": np.nan, "tafel_rmse_mV": np.nan}
    b, c = np.polyfit(np.log10(j[lo]), v_irfree[lo], 1)
    er = float(e_rev(temp_C))
    tafel = c + b * np.log10(j)
    rest = v_irfree - tafel
    out.update({
        "tafel_mV_dec": b * 1000.0,
        "tafel_intercept_V": c,
        "j0_A_cm2": 10 ** ((er - c) / b) if b > 0 else np.nan,
        "e_rev_V": er,
        "tafel_rmse_mV": float(np.sqrt(np.mean(rest[lo] ** 2)) * 1000.0),
    })
    for jj in (1.0, 3.0):
        k = np.argmin(np.abs(j - jj))
        if np.isclose(j[k], jj):
            out[f"eta_ohm_{jj:g}_mV"] = float(r[k] * j[k] * 1000.0)
            out[f"eta_kin_{jj:g}_mV"] = float((tafel[k] - er) * 1000.0)
            out[f"eta_rest_{jj:g}_mV"] = float(rest[k] * 1000.0)
    return out


def curve_indicators(pol: pd.DataFrame, geis: pd.DataFrame, curves: pd.DataFrame,
                     j_values=(0.1, 1.0, 2.0, 3.0)) -> pd.DataFrame:
    """Health indicators for every curve: V at fixed j, HFR at fixed j, and the fit parameters."""
    keys = ["loop", "technique", "cycle"]
    p = pol.merge(geis[keys + ["j_set", "hfr_ohm"]], on=keys + ["j_set"], how="left")
    p["hfr_ohm_cm2"] = p["hfr_ohm"] * CELL_AREA_CM2
    # where a GEIS is missing, use the curve median HFR
    p["hfr_ohm_cm2"] = p["hfr_ohm_cm2"].fillna(p.groupby(keys)["hfr_ohm_cm2"].transform("median"))
    rows = []
    for (lp, tq, cy), g in p.groupby(keys, sort=False):
        g = g.sort_values("j_set")
        r = {"loop": lp, "technique": tq, "cycle": cy}
        for jj in j_values:
            s = g[np.isclose(g["j_set"], jj)]
            r[f"V_{jj:g}"] = float(s["voltage_V"].iloc[0]) if len(s) else np.nan
            r[f"HFR_{jj:g}_mohm_cm2"] = float(s["hfr_ohm_cm2"].iloc[0] * 1000.0) if len(s) else np.nan
        r.update(fit_curve(g["j_set"], g["voltage_V"], g["hfr_ohm_cm2"], float(g["temp_C"].median())))
        rows.append(r)
    ind = pd.DataFrame(rows)
    return curves.merge(ind, on=keys, how="left")


def delta_v(pol: pd.DataFrame, curves_used: pd.DataFrame, ref_key: tuple) -> pd.DataFrame:
    """Delta V(j) of each used curve against a reference curve (loop, technique, cycle), in mV."""
    keys = ["loop", "technique", "cycle"]
    p = pol.merge(curves_used[keys + ["time_h"]].rename(columns={"time_h": "curve_time_h"}), on=keys)
    wide = p.pivot_table(index=keys + ["curve_time_h"], columns="j_set", values="voltage_V")
    ref = wide.xs(ref_key, level=keys, drop_level=True).iloc[0]
    return ((wide - ref) * 1000.0).reset_index()


# ------------------------------------------------------------------ reversible vs irreversible


def reversible_split(holds: pd.DataFrame, value: str = "j_80", n_edge: int = 3) -> pd.DataFrame:
    """Per loop: value at the start of the stress phase (after recovery) and at its end.

    The start value is the envelope used for the irreversible trend (values right after each
    restart); start - end is the reversible loss built up during the loop.
    """
    h = holds[holds["use"]].sort_values("time_h")
    rows = []
    for lp, g in h.groupby("loop"):
        if len(g) < 2 * n_edge:
            continue
        rows.append({"loop": lp, "time_start_h": g["time_h"].iloc[:n_edge].median(),
                     "time_end_h": g["time_h"].iloc[-n_edge:].median(),
                     "start": g[value].iloc[:n_edge].median(), "end": g[value].iloc[-n_edge:].median(),
                     "n_holds": len(g)})
    out = pd.DataFrame(rows)
    if len(out):
        out["reversible"] = out["start"] - out["end"]
    return out


# ------------------------------------------------------------------ rates and trend shape


def endpoint_rate_uV_h(t, y, a: float, b: float, half_window_h: float = 100.0) -> float:
    """(median near b - median near a) / (b - a), in uV/h: a rate from the two ends only."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ya = np.nanmedian(y[np.abs(t - a) <= half_window_h])
    yb = np.nanmedian(y[np.abs(t - b) <= half_window_h])
    return float((yb - ya) / (b - a) * 1e6)


def binned_rates(t, y, edges) -> pd.DataFrame:
    """Linear rate (uV/h for y in V) in each interval of edges."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b) & np.isfinite(y)
        rows.append({"from_h": a, "to_h": b, "n": int(m.sum()),
                     "rate_uV_h": linear_rate_uV_h(t[m], y[m]) if m.sum() > 2 else np.nan})
    return pd.DataFrame(rows)


def _hinge_design(t, breaks):
    cols = [np.ones_like(t), t] + [np.clip(t - b, 0, None) for b in breaks]
    return np.column_stack(cols)


def piecewise_linear(t, y, max_breaks: int = 4, min_seg_h: float = 1000.0, grid_h: float = 50.0) -> dict:
    """Continuous piecewise-linear fit, breakpoints added greedily while BIC improves.

    Returns the breakpoints (h), the slope of each segment (units of y per h) and the BIC path.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    n = len(t)
    if n < 5:
        raise ValueError(f"piecewise_linear needs at least 5 finite points, got {n}")

    def fit(br):
        X = _hinge_design(t, sorted(br))
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((y - X @ beta) ** 2))
        k = X.shape[1] + len(br)  # coefficients + breakpoint locations
        bic = n * np.log(rss / n) + k * np.log(n)
        return beta, rss, bic

    breaks: list[float] = []
    beta, rss, bic = fit(breaks)
    path = [{"n_breaks": 0, "bic": bic, "breaks": []}]
    grid = np.arange(t.min() + min_seg_h, t.max() - min_seg_h, grid_h)
    for _ in range(max_breaks):
        best = None
        for b in grid:
            if any(abs(b - x) < min_seg_h for x in breaks):
                continue
            _, r2, bic2 = fit(breaks + [b])
            if best is None or bic2 < best[1]:
                best = (b, bic2)
        if best is None or best[1] >= bic:
            break
        breaks.append(best[0])
        beta, rss, bic = fit(breaks)
        path.append({"n_breaks": len(breaks), "bic": bic, "breaks": sorted(breaks)})
    breaks = sorted(breaks)
    beta, rss, bic = fit(breaks)
    slopes = np.cumsum(beta[1:])
    edges = [float(t.min())] + breaks + [float(t.max())]
    return {"breaks_h": breaks, "slopes": slopes.tolist(), "segments": list(zip(edges[:-1], edges[1:])),
            "bic": bic, "rss": rss, "path": path, "beta": beta.tolist()}


def piecewise_predict(t, fit: dict) -> np.ndarray:
    X = _hinge_design(np.asarray(t, float), fit["breaks_h"])
    return X @ np.asarray(fit["beta"])


def trend_models(t, y) -> pd.DataFrame:
    """Linear, logarithmic and exponential laws fitted to y(t); AIC to compare (lower is better)."""
    from scipy.optimize import curve_fit

    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y) & (t > 0)
    t, y = t[ok], y[ok]
    n = len(t)
    if n < 5:
        return pd.DataFrame({"model": [], "params": [], "rmse": [], "aic": [], "delta_aic": []})
    models = {
        "linear": (lambda x, a, b: a + b * x, (y.mean(), 0.0)),
        "logarithmic": (lambda x, a, b: a + b * np.log(x), (y.mean(), 0.0)),
        "exponential": (lambda x, a, b, c: a + b * np.exp(x / c), (y.min(), 1e-3, t.max())),
    }
    rows = []
    for name, (f, p0) in models.items():
        try:
            p, _ = curve_fit(f, t, y, p0=p0, maxfev=20000)
            rss = float(np.sum((y - f(t, *p)) ** 2))
            rows.append({"model": name, "params": np.round(p, 6).tolist(), "rmse": np.sqrt(rss / n),
                         "aic": n * np.log(rss / n) + 2 * len(p)})
        except Exception as e:  # noqa: BLE001
            rows.append({"model": name, "params": None, "rmse": np.nan, "aic": np.nan, "error": str(e)})
    out = pd.DataFrame(rows)
    out["delta_aic"] = out["aic"] - out["aic"].min()
    return out.sort_values("aic").reset_index(drop=True)


def mask_sensitivity(t, y, intr: pd.DataFrame, a: float, b: float, recoveries=(0.0, 4.0, 8.0, 24.0)) -> pd.DataFrame:
    """Rate over [a, b] for several recovery-window lengths: how much the mask changes the answer."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    rows = []
    for r in recoveries:
        keep = ~recovery_mask(t, intr, r) & (t >= a) & (t <= b) & np.isfinite(y)
        rows.append({"recovery_h": r, "n": int(keep.sum()), "share_masked": float(1 - keep.sum() /
                     max(1, ((t >= a) & (t <= b)).sum())), "rate_uV_h": linear_rate_uV_h(t[keep], y[keep])})
    return pd.DataFrame(rows)


def loss_breakdown(curves: pd.DataFrame, at_h, half_window_h: float = 250.0, technique: int = 3, cycle: int = 2) -> pd.DataFrame:
    """Reversible, kinetic, ohmic and remaining part of the voltage at 3 A/cm2 (mV) around each date of at_h: medians
    of the usable curves of one kind (technique, cycle) within +/- half_window_h."""
    c = curves[(curves["technique"] == technique) & (curves["cycle"] == cycle) & curves["use"].astype(bool)]
    rows = []
    for h in at_h:
        g = c[(c["time_h"] - h).abs() <= half_window_h]
        rows.append({"time_h": h, "n_curves": len(g), "V_3_mV": 1000 * g["V_3"].median(),
                     "E_rev_mV": 1000 * g["e_rev_V"].median(), "kinetic_mV": g["eta_kin_3_mV"].median(),
                     "ohmic_mV": g["eta_ohm_3_mV"].median(), "rest_mV": g["eta_rest_3_mV"].median(),
                     "tafel_mV_dec": g["tafel_mV_dec"].median(), "HFR_mohm_cm2": g["HFR_3_mohm_cm2"].median()})
    return pd.DataFrame(rows)
