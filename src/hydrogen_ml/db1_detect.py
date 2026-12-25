"""DB1 fault and anomaly detection.

Ground truth: the 25 special events of the DB1 documentation (Table 3), with their type. Most are bench
faults (power, data acquisition, water and heater, bench transfers), not cell faults: a detector on the cell
signals can only see an event that changes those signals. An event counts as detectable when at least one
2 V hold lies in its window [start - pre_h, restart + post_h], restart = the first hold after the event end
(the cell is only seen again at the next stress phase).

Signals: one row per 60 min hold at 2 V (20 per ~50 h loop): current density j, temperature T and the HFR of
the impedance spectrum taken right after the hold.

Inputs: "residual" = each channel minus its trailing 100 h median (causal, current point excluded), or "raw"
= the channels themselves.

Detectors, all fitted on data labelled healthy only, thresholds from the training scores (no event is ever
used to tune them, so every event type is "new" to them):
1. residual z-score: robust z of each residual, score = max |z|;
2. PCA (2 of 3 components) with T2 and SPE, KDE control limits at 95 % (Zhang et al. 2024), score = the larger
   ratio of statistic to limit;
3. Isolation Forest;
4. data-gap check (not a cell signal): time since the previous hold divided by its usual value (within a stress
   phase or between two loops). It sees outages, not cell faults.
Modes: frozen (fitted once on the first healthy block, 150-2,300 h) or re-baselined (refitted every 1,000 h
on the previous 1,000 h outside event windows). Splits are contiguous in time, never random rows. The re-baselined
mode uses the documented event list to clean its training rows: a plant would need such a log while it runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .db1_health import BREAK_IN_H

FEATURES = ("j_A_cm2", "temp_C", "hfr_mohm_cm2")
FIT_WINDOW_H = (BREAK_IN_H, 2300.0)  # first healthy block: before the first event (2,344 h)
REFIT_H = 1000.0
PRE_H, POST_H = 1.0, 24.0
EPISODE_GAP_H = 6.0
QUANTILES = (0.95, 0.99, 0.995, 0.999)
UNPLANNED = ("power", "data acquisition", "water and heater", "bench transfer")


# --- events and labels ----------------------------------------------------------------------------

def event_type(text: str) -> str:
    t = text.lower()
    if "scheduled data extraction" in t:
        return "planned: data extraction"
    if "analytic" in t:
        return "planned: characterisation"
    if "waiting time" in t:
        return "planned: protocol change"
    if "transfer" in t and "heater" not in t:
        return "bench transfer"
    if "heater" in t or "pump" in t or "water" in t:
        return "water and heater"
    if "pc failure" in t or "buffer" in t:
        return "data acquisition"
    if "power" in t or "potentiostat" in t:
        return "power"
    return "other"


def typed_events(events: pd.DataFrame) -> pd.DataFrame:
    ev = events.copy().reset_index(drop=True)
    ev["type"] = ev["event"].map(event_type)
    ev["unplanned"] = ev["type"].isin(UNPLANNED)
    ev["event_id"] = np.arange(len(ev))
    return ev


def add_windows(events: pd.DataFrame, time_h, pre_h: float = PRE_H, post_h: float = POST_H) -> pd.DataFrame:
    """Event windows [start - pre_h, restart + post_h], where restart = the first hold at or after the event end.

    Between two stress phases the cell is not held at 2 V for ~30 h, so a fixed end + post_h could stop before
    the cell is seen again; anchoring post_h on the first hold after the event always covers the restart.
    """
    t = np.sort(np.asarray(time_h, float))
    ev = events.copy()
    i = np.searchsorted(t, ev["end_h"].to_numpy(float))
    restart = np.where(i < len(t), t[np.minimum(i, len(t) - 1)], ev["end_h"].to_numpy(float))
    ev["win_a"] = ev["time_h"] - pre_h
    ev["win_b"] = np.maximum(ev["end_h"].to_numpy(float), restart) + post_h
    return ev


def label_rows(time_h, events: pd.DataFrame) -> np.ndarray:
    """Index of the event whose window (add_windows) holds each time (the earliest one), -1 if none."""
    t = np.asarray(time_h, float)
    lab = np.full(len(t), -1)
    for _, r in events.sort_values("time_h", ascending=False).iterrows():
        lab[(t >= r["win_a"]) & (t <= r["win_b"])] = r["event_id"]
    return lab


# --- features ---------------------------------------------------------------------------------------

def hold_features(holds: pd.DataFrame, peis: pd.DataFrame) -> pd.DataFrame:
    """One row per hold at 2 V with j, T and the HFR of the PEIS right after it (technique 2, same loop and cycle)."""
    hf = peis.loc[peis["technique"] == 2, ["loop", "cycle", "hfr_mohm_cm2"]]
    d = holds[["loop", "cycle", "time_h", "j_A_cm2", "temp_C"]].merge(hf, on=["loop", "cycle"], how="left")
    d = d.dropna(subset=list(FEATURES)).sort_values("time_h").reset_index(drop=True)
    d["gap_h"] = np.r_[np.nan, np.diff(d["time_h"].to_numpy(float))]
    d["new_loop"] = np.r_[1, (np.diff(d["loop"].to_numpy()) != 0).astype(int)]
    return d


def trailing_residuals(d: pd.DataFrame, window_h: float = 100.0, min_points: int = 5) -> pd.DataFrame:
    """Each channel minus the median of the same channel over the previous window_h hours (current point excluded)."""
    idx = pd.to_datetime(d["time_h"].to_numpy() * 3600.0, unit="s")
    out = d.copy()
    for c in FEATURES:
        s = pd.Series(d[c].to_numpy(float), index=idx)
        base = s.rolling(f"{int(window_h * 3600)}s", closed="left", min_periods=min_points).median().to_numpy()
        out[f"res_{c}"] = d[c].to_numpy(float) - base
    return out


# --- detectors: fit(X) on healthy rows, score(X) -> higher = more abnormal ----------------------------

def _name(base: str, inputs: str) -> str:
    return f"{base} ({'residuals' if inputs == 'residual' else 'raw channels'})"


class ResidualZ:
    def __init__(self, inputs: str = "residual"):
        self.inputs = inputs
        self.name = _name("z-score", inputs)

    def fit(self, X):
        X = np.asarray(X, float)
        self.med = np.nanmedian(X, axis=0)
        self.mad = 1.4826 * np.nanmedian(np.abs(X - self.med), axis=0)
        self.mad = np.where(self.mad > 0, self.mad, np.nanstd(X, axis=0) + 1e-12)
        return self

    def score(self, X):
        z = np.abs((np.asarray(X, float) - self.med) / self.mad)
        return np.nanmax(z, axis=1)

    def contributions(self, X):
        return np.abs((np.asarray(X, float) - self.med) / self.mad)


def kde_limit(values, level: float = 0.99) -> float:
    """Upper control limit: the level-quantile of a Gaussian KDE of the training statistic."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    kde = stats.gaussian_kde(v)
    lo, hi = v.min() - 3 * v.std(), v.max() + 10 * v.std() + 1e-9
    return float(optimize.brentq(lambda x: kde.integrate_box_1d(-np.inf, x) - level, lo, hi))


class PCAMonitor:
    def __init__(self, inputs: str = "residual", n_components: int = 2, level: float = 0.95):
        self.inputs, self.k, self.level = inputs, n_components, level
        self.name = _name("PCA T2/SPE", inputs)

    def fit(self, X):
        X = np.asarray(X, float)
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0) + 1e-12
        Z = (X - self.mu) / self.sd
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        self.P = Vt[: self.k].T
        self.lam = (S[: self.k] ** 2) / (len(Z) - 1)
        t2, spe = self._stats(X)
        self.lim_t2, self.lim_spe = kde_limit(t2, self.level), kde_limit(spe, self.level)
        return self

    def _stats(self, X):
        Z = (np.asarray(X, float) - self.mu) / self.sd
        T = Z @ self.P
        t2 = np.sum(T**2 / self.lam, axis=1)
        E = Z - T @ self.P.T
        return t2, np.sum(E**2, axis=1)

    def score(self, X):
        t2, spe = self._stats(X)
        return np.maximum(t2 / self.lim_t2, spe / self.lim_spe)

    def contributions(self, X):
        """Per-variable contribution to the statistic that is further above its limit (root-cause hint)."""
        Z = (np.asarray(X, float) - self.mu) / self.sd
        T = Z @ self.P
        c_t2 = np.abs(Z * ((T / self.lam) @ self.P.T))
        c_spe = (Z - T @ self.P.T) ** 2
        t2, spe = self._stats(X)
        use_t2 = (t2 / self.lim_t2) >= (spe / self.lim_spe)
        return np.where(use_t2[:, None], c_t2, c_spe)


class IForest:
    def __init__(self, inputs: str = "residual", seed: int = 0):
        self.inputs, self.seed = inputs, seed
        self.name = _name("Isolation Forest", inputs)

    def fit(self, X):
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler().fit(X)
        self.m = IsolationForest(n_estimators=200, random_state=self.seed).fit(self.scaler.transform(X))
        return self

    def score(self, X):
        return -self.m.score_samples(self.scaler.transform(np.asarray(X, float)))

    def contributions(self, X):
        return np.abs(self.scaler.transform(np.asarray(X, float)))


class GapCheck:
    """Alarm when the time since the previous hold is long for its kind (inside a stress phase or between loops)."""
    name = "data-gap check"
    inputs = "gap"
    root_names = ("data gap",)

    def fit(self, X):
        X = np.asarray(X, float)
        self.usual = {k: float(np.median(X[X[:, 1] == k, 0])) for k in (0, 1)}
        return self

    def score(self, X):
        X = np.asarray(X, float)
        return X[:, 0] / np.where(X[:, 1] == 1, self.usual[1], self.usual[0])

    def contributions(self, X):
        return np.ones((len(X), 1))


def detector_factories(seed: int = 0) -> dict:
    """Name -> function that returns a fresh detector (the set compared in `run_all`)."""
    return {"z-score (residuals)": lambda: ResidualZ("residual"),
            "PCA T2/SPE (residuals)": lambda: PCAMonitor("residual"),
            "Isolation Forest (residuals)": lambda: IForest("residual", seed),
            "z-score (raw channels)": lambda: ResidualZ("raw"),
            "PCA T2/SPE (raw channels)": lambda: PCAMonitor("raw"),
            "Isolation Forest (raw channels)": lambda: IForest("raw", seed),
            "data-gap check": GapCheck}


def _inputs(d: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "gap":
        return d[["gap_h", "new_loop"]].to_numpy(float)
    cols = [f"res_{c}" for c in FEATURES] if kind == "residual" else list(FEATURES)
    return d[cols].to_numpy(float)


# --- running a detector -----------------------------------------------------------------------------

def run_detector(d: pd.DataFrame, labels: np.ndarray, make, mode: str = "rebaselined",
                 fit_window=FIT_WINDOW_H, refit_h: float = REFIT_H, quantiles=QUANTILES) -> pd.DataFrame:
    """Scores and thresholds for every row after fit_window[1] (the test period).

    make: a function returning a fresh detector. Training rows: inside the fit window (frozen) or the previous
    refit_h hours (re-baselined), always outside event windows and with finite inputs.
    """
    proto = make()
    X = _inputs(d, proto.inputs)
    t = d["time_h"].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    healthy = ok & (labels < 0)
    test_start = fit_window[1]
    blocks = [(test_start, np.inf, fit_window)] if mode == "frozen" else [
        (a, a + refit_h, (a - refit_h, a)) for a in np.arange(test_start, t.max() + refit_h, refit_h)]
    rows = []
    for a, b, (fa, fb) in blocks:
        tr = healthy & (t >= max(fa, fit_window[0])) & (t < fb)
        te = ok & (t >= a) & (t < b)
        if te.sum() == 0:
            continue
        if tr.sum() < 50:  # too few healthy rows (long events): keep the previous model
            if not rows:
                continue
        else:
            det = make().fit(X[tr])
            train_scores = det.score(X[tr])
            thr = {q: float(np.quantile(train_scores, q)) for q in quantiles}
            fitted = (max(fa, fit_window[0]), fb)  # window of the model in use, also when a later refit is skipped
        s = det.score(X[te])
        contrib = det.contributions(X[te])
        blk = pd.DataFrame({"time_h": t[te], "score": s, "event_id": labels[te],
                            "fit_from_h": fitted[0], "fit_to_h": fitted[1],
                            "root_variable": np.array(getattr(proto, "root_names", FEATURES))[np.argmax(contrib, axis=1)]})
        for q in quantiles:
            blk[f"thr_{q}"] = thr[q]
        rows.append(blk)
    out = pd.concat(rows, ignore_index=True)
    out["detector"], out["mode"] = proto.name, mode
    return out


def combine_runs(runs: list, name: str = "either") -> pd.DataFrame:
    """OR of several detectors, on the rows that all of them scored: score = the largest score/threshold ratio
    (one score column per quantile), threshold 1."""
    keep = set(runs[0]["time_h"])
    for r in runs[1:]:
        keep &= set(r["time_h"])
    rs = [r[r["time_h"].isin(keep)].sort_values("time_h").reset_index(drop=True) for r in runs]
    out = rs[0][["time_h", "event_id"]].copy()
    ratios = {q: np.array([r["score"].to_numpy() / r[f"thr_{q}"].to_numpy() for r in rs]) for q in QUANTILES}
    for q in QUANTILES:
        out[f"score_{q}"] = ratios[q].max(axis=0)
        out[f"thr_{q}"] = 1.0
    out["score"] = out["score_0.99"]
    best = np.argmax(ratios[0.99], axis=0)
    out["root_variable"] = np.array([r["root_variable"].to_numpy() for r in rs])[best, np.arange(len(out))]
    out["detector"], out["mode"] = name, rs[0]["mode"].iloc[0]
    return out


def _alarm(run: pd.DataFrame, q: float) -> np.ndarray:
    s = run[f"score_{q}"] if f"score_{q}" in run else run["score"]
    return s.to_numpy() > run[f"thr_{q}"].to_numpy()


def episodes(times, gap_h: float = EPISODE_GAP_H) -> np.ndarray:
    """Start times of alarm episodes: alarms closer than gap_h belong to one episode."""
    t = np.sort(np.asarray(times, float))
    if len(t) == 0:
        return t
    return t[np.r_[True, np.diff(t) > gap_h]]


def evaluate(run: pd.DataFrame, events: pd.DataFrame, q: float) -> dict:
    """Detection per event, false alarms per 1,000 h of normal operation, delays, per-type recall.

    Alarm episodes are counted by where their alarms lie: in the windows of unplanned events (true), in the windows
    of planned work, or outside every window (false). One event can raise several episodes, so the number of true
    episodes is not the number of detected events; `false_episode_share` = false / (false + true), planned work left
    out."""
    alarm = _alarm(run, q)
    t = run["time_h"].to_numpy()
    lab = run["event_id"].to_numpy()
    t0, t1 = t.min(), t.max()
    ev = events[(events["win_b"] >= t0) & (events["win_a"] <= t1)]
    per_event = []
    for _, e in ev.iterrows():
        m = lab == e["event_id"]
        hit = m & alarm
        per_event.append({"event_id": e["event_id"], "type": e["type"], "unplanned": e["unplanned"],
                          "time_h": e["time_h"], "n_rows": int(m.sum()), "detectable": bool(m.sum() > 0),
                          "detected": bool(hit.any()),
                          "delay_h": float(t[hit].min() - e["time_h"]) if hit.any() else np.nan})
    pe = pd.DataFrame(per_event, columns=["event_id", "type", "unplanned", "time_h", "n_rows", "detectable",
                                          "detected", "delay_h"])
    # normal operation time: test period minus event windows (union), in h
    win = sorted((max(t0, a), min(t1, b)) for a, b in zip(ev["win_a"], ev["win_b"]))
    covered, cur_a, cur_b = 0.0, None, None
    for a, b in win:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                covered += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        covered += cur_b - cur_a
    normal_h = (t1 - t0) - covered
    fa = episodes(t[alarm & (lab < 0)])
    unplanned = np.isin(lab, events.loc[events["unplanned"], "event_id"])
    n_true = len(episodes(t[alarm & unplanned]))
    n_planned = len(episodes(t[alarm & (lab >= 0) & ~unplanned]))
    u = pe[pe["unplanned"] & pe["detectable"]]
    per_type = u.groupby("type")["detected"].mean()
    return {"q": q, "n_unplanned_detectable": int(len(u)), "detection_rate": float(u["detected"].mean()) if len(u) else np.nan,
            "median_delay_h": float(u["delay_h"].median()) if u["detected"].any() else np.nan,
            "false_alarms_per_1000h": 1000.0 * len(fa) / normal_h, "false_alarm_share_rows": float(alarm[lab < 0].mean()),
            "min_type_recall": float(per_type.min()) if len(per_type) else np.nan,
            "per_type_recall": per_type.round(3).to_dict(),
            "planned_detected": int(pe.loc[~pe["unplanned"] & pe["detectable"], "detected"].sum()),
            "planned_detectable": int((~pe["unplanned"] & pe["detectable"]).sum()),
            "false_episodes": len(fa), "true_episodes": n_true, "planned_episodes": n_planned,
            "false_episode_share": len(fa) / (len(fa) + n_true) if len(fa) + n_true else np.nan,
            "per_event": pe, "false_alarm_times": fa}


def false_alarms_by_age(run: pd.DataFrame, events: pd.DataFrame, q: float, bin_h: float = 2000.0) -> pd.DataFrame:
    """False-alarm episodes per 1,000 h of normal operation in bins of cell age."""
    t = run["time_h"].to_numpy()
    edges = np.arange(np.floor(t.min() / bin_h) * bin_h, t.max() + bin_h, bin_h)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        r = run[(run["time_h"] >= a) & (run["time_h"] < b)]
        if len(r) < 20:
            continue
        ev = evaluate(r, events, q)
        rows.append({"from_h": a, "to_h": b, "mid_h": (a + b) / 2, "false_alarms_per_1000h": ev["false_alarms_per_1000h"],
                     "normal_rows_flagged": ev["false_alarm_share_rows"], "n_rows": len(r)})
    return pd.DataFrame(rows)


def root_causes(run: pd.DataFrame, events: pd.DataFrame, q: float) -> pd.DataFrame:
    """Most frequent root-cause variable among the alarms inside each event type's windows."""
    alarm = _alarm(run, q)
    r = run[alarm & (run["event_id"].to_numpy() >= 0)].merge(events[["event_id", "type"]], on="event_id")
    if r.empty:
        return pd.DataFrame(columns=["type", "root_variable", "share", "n_alarms"])
    g = r.groupby("type")["root_variable"]
    return pd.DataFrame({"root_variable": g.agg(lambda s: s.value_counts().index[0]),
                         "share": g.agg(lambda s: s.value_counts(normalize=True).iloc[0]),
                         "n_alarms": g.size()}).reset_index()


# --- supervised classifier: random rows vs time blocks, and a held-out event type -----------------------------

def supervised_split_check(d: pd.DataFrame, labels: np.ndarray, events: pd.DataFrame, n_blocks: int = 5,
                           seed: int = 0) -> pd.DataFrame:
    """A random forest trained on event labels (unplanned windows = 1), scored three ways: random 5-fold rows,
    5 contiguous time blocks, and leave-one-event-type-out. Shows why random rows flatter a classifier."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import KFold

    X = d[list(FEATURES)].to_numpy(float)
    t = d["time_h"].to_numpy(float)
    unpl = set(events.loc[events["unplanned"], "event_id"])
    y = np.isin(labels, list(unpl)).astype(int)
    types = events.set_index("event_id")["type"].reindex(labels).to_numpy()

    def fit_pred(tr, te):
        m = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1,
                                   class_weight="balanced").fit(X[tr], y[tr])
        return m.predict_proba(X[te])[:, 1]

    rows = []
    for name, folds in (("random rows (5-fold)", list(KFold(5, shuffle=True, random_state=seed).split(X))),
                        ("contiguous time blocks (5)", [(np.nonzero(~((t >= a) & (t < b)))[0], np.nonzero((t >= a) & (t < b))[0])
                                                        for a, b in zip(np.quantile(t, np.linspace(0, 1, n_blocks + 1))[:-1],
                                                                        np.r_[np.quantile(t, np.linspace(0, 1, n_blocks + 1))[1:-1], np.inf])])):
        p = np.zeros(len(y))
        for tr, te in folds:
            if y[tr].sum() == 0:
                continue
            p[te] = fit_pred(tr, te)
        rows.append({"split": name, "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
                     "recall_at_0.5": recall_score(y, p >= 0.5), "positive_share": y.mean()})
    for ty in UNPLANNED:
        held = types == ty
        if held.sum() == 0:
            continue
        tr = np.nonzero(~held)[0]
        te = np.nonzero(held)[0]
        p = fit_pred(tr, te)
        rows.append({"split": f"held-out type: {ty}", "roc_auc": np.nan, "average_precision": np.nan,
                     "recall_at_0.5": float(np.mean(p >= 0.5)), "positive_share": float(held.mean())})
    return pd.DataFrame(rows)


# --- summary tables -------------------------------------------------------------------------------------------

def run_all(d: pd.DataFrame, labels: np.ndarray, seed: int = 0, modes=("frozen", "rebaselined")) -> dict:
    """Every detector of detector_factories in every mode, plus the OR of the residual z-score and the gap check."""
    runs = {}
    for name, make in detector_factories(seed).items():
        for mode in modes:
            runs[(name, mode)] = run_detector(d, labels, make, mode)
    for mode in modes:
        name = "z-score (residuals) + data-gap check"
        runs[(name, mode)] = combine_runs([runs[("z-score (residuals)", mode)], runs[("data-gap check", mode)]], name)
    return runs


def metrics_table(runs: dict, events: pd.DataFrame, q: float = 0.99) -> pd.DataFrame:
    """Detector table: one row per detector and mode at one threshold quantile."""
    rows = []
    for (name, mode), run in runs.items():
        r = evaluate(run, events, q)
        row = {"detector": name, "mode": mode, "threshold_quantile": q,
               "unplanned_events_detectable": r["n_unplanned_detectable"],
               "detection_rate": r["detection_rate"], "median_delay_h": r["median_delay_h"],
               "false_alarms_per_1000h": r["false_alarms_per_1000h"],
               "normal_holds_flagged": r["false_alarm_share_rows"], "min_type_recall": r["min_type_recall"],
               "planned_detected": f"{r['planned_detected']}/{r['planned_detectable']}"}
        row.update({f"recall: {k}": v for k, v in r["per_type_recall"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_table(runs: dict, events: pd.DataFrame, quantiles=QUANTILES) -> pd.DataFrame:
    """Detection rate and false alarms for each threshold quantile."""
    rows = []
    for (name, mode), run in runs.items():
        for q in quantiles:
            r = evaluate(run, events, q)
            rows.append({"detector": name, "mode": mode, "q": q, "detection_rate": r["detection_rate"],
                         "false_alarms_per_1000h": r["false_alarms_per_1000h"],
                         "normal_holds_flagged": r["false_alarm_share_rows"]})
    return pd.DataFrame(rows)


def per_event_table(runs: dict, events: pd.DataFrame, names: list, mode: str = "frozen", q: float = 0.99) -> pd.DataFrame:
    """Detected (and delay in h) per event for a few detectors."""
    out = events[["event_id", "time_h", "end_h", "type", "event"]].copy()
    for n in names:
        pe = evaluate(runs[(n, mode)], events, q)["per_event"].set_index("event_id")
        out[f"{n}: detected"] = out["event_id"].map(pe["detected"])
        out[f"{n}: delay_h"] = out["event_id"].map(pe["delay_h"])
        out[f"{n}: rows"] = out["event_id"].map(pe["n_rows"])
    return out


def timeline_frame(score_run: pd.DataFrame, gap_run: pd.DataFrame, q: float = 0.99) -> pd.DataFrame:
    """Panel a: score / threshold of one detector per row, whether the row is in an event window, gap alarms."""
    gap_t = set(gap_run.loc[gap_run["score"] > gap_run[f"thr_{q}"], "time_h"])
    return pd.DataFrame({"time_h": score_run["time_h"], "ratio": score_run["score"] / score_run[f"thr_{q}"],
                         "in_window": score_run["event_id"] >= 0, "gap_alarm": score_run["time_h"].isin(gap_t)})


# --- how much of the detection rate is chance ----------------------------------------------------------------------
def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a proportion k / n."""
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(mid - half), float(mid + half)


def chance_detections(run: pd.DataFrame, events: pd.DataFrame, q: float = 0.99, n_draws: int = 2000,
                      max_window_h: float = 200.0, seed: int = 0) -> dict:
    """Unplanned events that this detector would "find" in normal operation, by false alarms alone.

    The window of each detectable unplanned event (its length capped at max_window_h) is moved to a random time of the
    test period where it holds rows and touches no event window; it counts as a hit when a false alarm falls inside.
    Returns the number of events, the mean number of hits, its 5 and 95 % quantiles over the draws, and
    `p_at_least(k)`, a function that gives the share of draws with k hits or more."""
    alarm = _alarm(run, q)
    t, lab = run["time_h"].to_numpy(float), run["event_id"].to_numpy()
    ev = evaluate(run, events, q)["per_event"]
    ids = ev.loc[ev["unplanned"] & ev["detectable"], "event_id"]
    w = events[events["event_id"].isin(ids)]
    lengths = np.minimum(w["win_b"].to_numpy(float) - w["win_a"].to_numpy(float), max_window_h)
    false_t, event_t = t[alarm & (lab < 0)], t[lab >= 0]
    rng = np.random.default_rng(seed)
    hits = np.zeros((n_draws, len(lengths)), bool)
    for j, L in enumerate(lengths):
        a = np.empty(0)
        for _ in range(100):  # windows that hold at least one row and touch no event
            if len(a) >= n_draws:
                break
            c = rng.uniform(t.min(), t.max() - L, 4 * n_draws)
            n_ev = np.searchsorted(event_t, c + L, "right") - np.searchsorted(event_t, c, "left")
            n_all = np.searchsorted(t, c + L, "right") - np.searchsorted(t, c, "left")
            a = np.r_[a, c[(n_ev == 0) & (n_all > 0)]]
        if len(a) < n_draws:
            raise ValueError(f"no stretch without an event is long enough for a window of {L:.0f} h")
        a = a[:n_draws]
        hits[:, j] = np.searchsorted(false_t, a + L, "right") > np.searchsorted(false_t, a, "left")
    n = hits.sum(1)
    return {"n_events": len(lengths), "mean_hits": float(n.mean()), "q05": float(np.quantile(n, 0.05)),
            "q95": float(np.quantile(n, 0.95)), "p_at_least": lambda k: float((n >= k).mean())}
