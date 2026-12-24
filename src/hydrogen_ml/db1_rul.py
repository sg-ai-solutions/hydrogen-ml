"""DB1 degradation forecast and remaining useful life.

Protocol (the "right" evaluation, forward in time):
1. Health indicator: rise of the cell voltage at 3 A/cm2 (temperature-corrected, third curve after
   the stress phase, clean curves only, break-in left out) above its median over the first 500 h, in mV.
   One value per ~50 h loop.
2. Regimes: the transition 13,608-15,136 h (bench transfers, heater failures) is left out. A model
   is reset at the start of each regime (the move to a new channel is a documented event that an
   operator knows about); `reset=False` gives the test where the model is not told.
3. Rolling origin: forecasts are issued at many origins t0; a model sees only the points with
   t <= t0 (same regime). Targets are the observed points nearest to t0 + h (within 25 h).
4. Direct multi-step: each horizon is forecast from t0, never by feeding forecasts back in.
5. Every model returns quantiles, so that interval coverage can be checked.

Models: persistence, linear trend (whole regime, last 2,000 h), Kalman filter on a local linear
trend (the linear-state EKF of Bressel et al. 2016), Gaussian process regression, particle filter on
linear, exponential and logarithmic laws, quantile gradient boosting on lagged features.

RUL is the time until the indicator reaches +X mV. The true end of life is the first time the
centred median of 5 points reaches X (known afterwards, so that the date does not lag the data).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

HORIZONS_H = (50, 100, 500, 1000, 2000)  # one loop (~50 h) is the shortest horizon the curves allow
QUANTILES = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
LEVELS = (0.5, 0.8, 0.9)  # central intervals: (0.25, 0.75), (0.10, 0.90), (0.05, 0.95)
MATCH_H = 25.0
THRESHOLDS_MV = (25.0, 50.0, 75.0)
RUL_GRID_H = 50.0
RUL_MAX_H = 30000.0


# --- data -----------------------------------------------------------------------------------------

def health_series(curves_ind: pd.DataFrame, transition: tuple, break_in_h: float = 150.0,
                  baseline_h: float = 500.0, value: str = "V_3_Tc") -> pd.DataFrame:
    """One point per loop: time_h, dv_mV (rise above the median of the first `baseline_h` h), regime 0/1.

    Points inside the transition are dropped; break-in points are dropped.
    """
    s = curves_ind[(curves_ind["technique"] == 3) & (curves_ind["cycle"] == 2) & curves_ind["use"]]
    s = s[s["time_h"] >= break_in_h].sort_values("time_h")
    base = s.loc[s["time_h"] < baseline_h, value].median()
    if not np.isfinite(base):
        raise ValueError(f"no clean point before {baseline_h} h to set the baseline")
    out = pd.DataFrame({"loop": s["loop"].to_numpy(), "time_h": s["time_h"].to_numpy(float),
                        "dv_mV": (s[value].to_numpy(float) - base) * 1000.0})
    in_tr = (out["time_h"] >= transition[0]) & (out["time_h"] < transition[1])
    out = out[~in_tr & np.isfinite(out["dv_mV"])].reset_index(drop=True)
    out["regime"] = (out["time_h"] >= transition[1]).astype(int)
    out.attrs["baseline_V"] = float(base)
    return out


def nearest_target(t_obs, y_obs, t_query, tol_h: float = MATCH_H) -> np.ndarray:
    """Observed y nearest to each query time, NaN when no point lies within tol_h."""
    t_obs = np.asarray(t_obs, float)
    y_obs = np.asarray(y_obs, float)
    tq = np.atleast_1d(np.asarray(t_query, float))
    idx = np.clip(np.searchsorted(t_obs, tq), 1, len(t_obs) - 1)
    left, right = idx - 1, idx
    pick = np.where(np.abs(t_obs[left] - tq) <= np.abs(t_obs[right] - tq), left, right)
    out = y_obs[pick].copy()
    out[np.abs(t_obs[pick] - tq) > tol_h] = np.nan
    return out


def level(y, k: int = 3) -> float:
    """Current level: mean of the last k points (causal)."""
    y = np.asarray(y, float)
    return float(np.mean(y[-k:]))


def _gauss_q(mu, sd):
    mu = np.asarray(mu, float)[:, None]
    sd = np.maximum(np.asarray(sd, float), 1e-9)[:, None]
    return mu + sd * stats.norm.ppf(QUANTILES)[None, :]


def _t_q(mu, sd, dof):
    mu = np.asarray(mu, float)[:, None]
    sd = np.maximum(np.asarray(sd, float), 1e-9)[:, None]
    return mu + sd * stats.t.ppf(QUANTILES, dof)[None, :]


# --- models: fit(t, y) on the past only, predict(t_future) -> quantiles (n, len(QUANTILES)) -------

class Persistence:
    """Last level carried forward; interval from the model's own past errors at the same horizon."""
    name = "persistence"
    extrapolates = False

    def fit(self, t, y):
        self.t, self.y = np.asarray(t, float), np.asarray(y, float)
        self.t0, self.lev = self.t[-1], level(self.y)
        return self

    def predict(self, t_future):
        tf = np.atleast_1d(np.asarray(t_future, float))
        out = np.empty((len(tf), len(QUANTILES)))
        for i, h in enumerate(tf - self.t0):
            errs = self._past_errors(h)
            half = np.quantile(np.abs(errs), 2 * np.abs(QUANTILES - 0.5)) if len(errs) >= 5 else np.full(len(QUANTILES), np.nan)
            out[i] = self.lev + np.sign(QUANTILES - 0.5) * half
            out[i, QUANTILES == 0.5] = self.lev  # the level needs no past errors, only the interval does
        return out

    def _past_errors(self, h):
        t, y = self.t, self.y
        errs = []
        for i in range(2, len(t)):
            if t[i] + h > self.t0 + MATCH_H:
                break
            target = nearest_target(t, y, t[i] + h)[0]
            if np.isfinite(target):
                errs.append(target - y[i - 2:i + 1].mean())
        return np.asarray(errs)


class LinearTrend:
    """Ordinary least squares on the regime's past (or its last `window_h` hours); t-distribution interval."""
    extrapolates = True

    def __init__(self, window_h: float | None = None):
        self.window_h = window_h
        self.name = "linear" if window_h is None else f"linear (last {window_h:,.0f} h)"

    def fit(self, t, y):
        t, y = np.asarray(t, float), np.asarray(y, float)
        if self.window_h is not None:
            m = t >= t[-1] - self.window_h
            t, y = t[m], y[m]
        self.tm = t.mean()
        X = np.column_stack([np.ones_like(t), t - self.tm])
        self.beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ self.beta
        self.dof = max(1, len(t) - 2)
        self.s = float(np.sqrt(res @ res / self.dof))
        self.xtx_inv = np.linalg.inv(X.T @ X)
        return self

    @property
    def slope_uV_h(self) -> float:
        return float(self.beta[1] * 1000.0)  # mV/h -> uV/h

    def predict(self, t_future):
        tf = np.atleast_1d(np.asarray(t_future, float))
        X = np.column_stack([np.ones_like(tf), tf - self.tm])
        mu = X @ self.beta
        sd = self.s * np.sqrt(1 + np.einsum("ij,jk,ik->i", X, self.xtx_inv, X))
        return _t_q(mu, sd, self.dof)


class KalmanTrend:
    """Kalman filter on a local linear trend (level, slope) with irregular time steps.

    State noise: level q_l per h (reversible jumps) and slope q_s (integrated random walk); observation
    noise r. The three variances are estimated by maximum likelihood on the past points at each origin.
    """
    name = "Kalman (linear state)"
    extrapolates = True
    scale_h = 1000.0  # time in kh inside the filter
    _cache: dict = {}
    floor = np.array([0.1, 1e-4, 1e-4])  # r >= 0.1 mV2: the likelihood can push r to 0 on a few points

    def fit(self, t, y):
        t = np.asarray(t, float) / self.scale_h
        y = np.asarray(y, float)
        key = (t.tobytes(), y.tobytes())
        if key not in self._cache:  # the particle filters reuse these noise estimates at the same origin
            dy = np.diff(y)
            r0 = max(np.var(dy) / 2, 1e-4)
            x0 = np.log([r0, r0 * 0.5, r0 * 0.1])
            best = optimize.minimize(lambda p: -self._filter(t, y, np.maximum(np.exp(p), self.floor))[0], x0, method="Nelder-Mead",
                                     options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-3})
            if len(self._cache) > 500:
                self._cache.clear()
            self._cache[key] = np.maximum(np.exp(best.x), self.floor)
        self.params = self._cache[key]
        _, self.x, self.P = self._filter(t, y, self.params)
        self.t0 = t[-1]
        return self

    @staticmethod
    def _Q(dt, q_l, q_s):
        return np.array([[q_l * dt + q_s * dt**3 / 3, q_s * dt**2 / 2], [q_s * dt**2 / 2, q_s * dt]])

    def _filter(self, t, y, params):
        r, q_l, q_s = params
        slope0 = np.polyfit(t[: min(len(t), 10)], y[: min(len(t), 10)], 1)[0] if len(t) >= 3 else 0.0
        x = np.array([y[0], slope0])
        P = np.diag([r, 100.0])
        ll = 0.0
        for i in range(1, len(t)):
            dt = t[i] - t[i - 1]
            F = np.array([[1.0, dt], [0.0, 1.0]])
            x = F @ x
            P = F @ P @ F.T + self._Q(dt, q_l, q_s)
            S = P[0, 0] + r
            v = y[i] - x[0]
            ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
            K = P[:, 0] / S
            x = x + K * v
            P = P - np.outer(K, P[0, :])
        return ll, x, P

    def predict(self, t_future):
        tf = np.atleast_1d(np.asarray(t_future, float)) / self.scale_h
        r, q_l, q_s = self.params
        mu, sd = np.empty(len(tf)), np.empty(len(tf))
        for i, h in enumerate(tf - self.t0):
            F = np.array([[1.0, h], [0.0, 1.0]])
            P = F @ self.P @ F.T + self._Q(h, q_l, q_s)
            mu[i] = (F @ self.x)[0]
            sd[i] = np.sqrt(P[0, 0] + r)
        return _gauss_q(mu, sd)


class GPTrend:
    """Gaussian process: linear kernel + squared-exponential + white noise, hyperparameters by marginal likelihood."""
    name = "Gaussian process"
    extrapolates = True

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, t, y):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel as C, DotProduct, RBF, WhiteKernel

        t, y = np.asarray(t, float), np.asarray(y, float)
        self.t_off, self.t_scale = t[0], 1000.0
        self.y_off, self.y_scale = y.mean(), max(y.std(), 1e-6)
        X = ((t - self.t_off) / self.t_scale)[:, None]
        z = (y - self.y_off) / self.y_scale
        kernel = (C(0.1, (1e-4, 1e2)) * DotProduct(1.0, (1e-3, 1e2))
                  + C(0.1, (1e-4, 1e2)) * RBF(1.0, (0.2, 20.0))
                  + WhiteKernel(0.05, (1e-4, 1.0)))
        self.gp = GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=2, random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.gp.fit(X, z)
        return self

    def predict(self, t_future):
        tf = np.atleast_1d(np.asarray(t_future, float))
        mu, sd = self.gp.predict(((tf - self.t_off) / self.t_scale)[:, None], return_std=True)
        return _gauss_q(mu * self.y_scale + self.y_off, sd * self.y_scale)


class ParticleFilterLaw:
    """Particle filter on a degradation state (level, rate) whose rate follows a law (Zhou et al. 2017 style).

    Between two points (step d in kh, age tau since the regime start):
      linear:       rate constant;                        level += rate * d
      exponential:  rate *= exp(c d) (c < 0 slows down);  level += rate (exp(c d) - 1) / c
      logarithmic:  rate falls as 1 / (c + tau);          level += rate (c + tau) ln((c + tau + d) / (c + tau))
    plus random-walk noise on level and rate. The noise variances (observation r, level q_l, rate q_s) are those
    of the Kalman filter fitted by maximum likelihood on the same past points, so that the laws are compared
    with the same noise; c is drawn from a broad prior and kept by resampling (small jitter).
    """
    extrapolates = True
    scale_h = 1000.0

    def __init__(self, law: str = "linear", n: int = 2000, seed: int = 0, noise: tuple | None = None):
        if law not in ("linear", "exponential", "logarithmic"):
            raise ValueError(f"unknown law {law!r}")
        self.law, self.n, self.seed, self.noise = law, n, seed, noise
        self.name = f"particle filter ({law})"

    def _step(self, lev, rate, c, tau, d, rng):
        if self.law == "linear":
            lev = lev + rate * d
        elif self.law == "exponential":
            g = np.expm1(c * d) / np.where(np.abs(c) < 1e-6, 1e-6, c)
            g = np.where(np.abs(c) < 1e-6, d, g)
            lev, rate = lev + rate * g, rate * np.exp(c * d)
        else:
            lev = lev + rate * (c + tau) * np.log1p(d / (c + tau))
            rate = rate * (c + tau) / (c + tau + d)
        _, q_l, q_s = self.params
        lev = lev + rng.normal(0, np.sqrt(q_l * d), lev.shape)
        rate = rate + rng.normal(0, np.sqrt(q_s * d), rate.shape)
        if self.law != "linear":
            c = c + rng.normal(0, 0.01 * np.sqrt(d), c.shape)
            c = np.clip(c, -3.0, 1.0) if self.law == "exponential" else np.clip(c, 0.01, 50.0)
        return lev, rate, c

    def fit(self, t, y):
        rng = np.random.default_rng(self.seed)
        t = np.asarray(t, float) / self.scale_h
        y = np.asarray(y, float)
        self.params = self.noise if self.noise is not None else KalmanTrend().fit(t * self.scale_h, y).params
        r = self.params[0]
        n = self.n
        k = min(len(t), 10)
        slope0 = np.polyfit(t[:k], y[:k], 1)[0] if k >= 3 else 0.0
        lev = rng.normal(y[0], np.sqrt(r), n)
        rate = rng.normal(slope0, 10.0, n)
        if self.law == "exponential":
            c = rng.uniform(-1.5, 0.5, n)
        elif self.law == "logarithmic":
            c = np.exp(rng.uniform(np.log(0.05), np.log(10.0), n))
        else:
            c = np.zeros(n)
        self.t_s = t[0]
        for i in range(1, len(t)):
            lev, rate, c = self._step(lev, rate, c, t[i - 1] - self.t_s, t[i] - t[i - 1], rng)
            logw = -0.5 * (y[i] - lev) ** 2 / r
            w = np.exp(logw - logw.max())
            w /= w.sum()
            idx = rng.choice(n, n, p=w)  # resample every step (bootstrap filter)
            lev, rate, c = lev[idx], rate[idx], c[idx]
        self.state = (lev, rate, c)
        self.t0 = t[-1]
        return self

    def predict(self, t_future, rng_seed: int | None = None):
        rng = np.random.default_rng(self.seed + 1 if rng_seed is None else rng_seed)
        tf = np.atleast_1d(np.asarray(t_future, float)) / self.scale_h
        order = np.argsort(tf)
        lev, rate, c = (a.copy() for a in self.state)
        now = self.t0
        out = np.empty((len(tf), len(QUANTILES)))
        for j in order:
            d = tf[j] - now
            if d > 0:
                lev, rate, c = self._step(lev, rate, c, now - self.t_s, d, rng)
                now = tf[j]
            obs = lev + rng.normal(0, np.sqrt(self.params[0]), lev.shape)
            out[j] = np.quantile(obs, QUANTILES)
        return out


def lag_features(t, y, i: int) -> np.ndarray:
    """Features at point i from points 0..i only: level, slopes over the last 500 and 1,500 h, change over 200 h."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    lev = y[max(0, i - 2): i + 1].mean()
    feats = [lev]
    for w in (500.0, 1500.0):
        m = (t >= t[i] - w) & (np.arange(len(t)) <= i)
        feats.append(np.polyfit(t[m], y[m], 1)[0] * 1000.0 if m.sum() >= 3 else np.nan)
    j = np.searchsorted(t, t[i] - 200.0)
    feats.append(lev - y[j] if j < i else np.nan)
    return np.array(feats)


def training_pairs(t, y, h: float, t_origin: float):
    """(features, target change) pairs whose target is observed at or before t_origin: no look-ahead."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    X, z, ti = [], [], []
    for i in range(len(t)):
        if t[i] + h + MATCH_H > t_origin:
            break
        target = nearest_target(t, y, t[i] + h)[0]
        if np.isfinite(target):
            f = lag_features(t, y, i)
            X.append(f)
            z.append(target - f[0])
            ti.append(t[i])
    return np.array(X).reshape(-1, 4), np.array(z), np.array(ti)


class QuantileGBM:
    """Direct multi-step quantile gradient boosting on lag features (one model per horizon and quantile)."""
    name = "quantile boosting"
    extrapolates = False
    min_pairs = 30

    def __init__(self, seed: int = 0, max_iter: int = 150):
        self.seed, self.max_iter = seed, max_iter

    def fit(self, t, y):
        self.t, self.y = np.asarray(t, float), np.asarray(y, float)
        self.t0 = self.t[-1]
        self.f0 = lag_features(self.t, self.y, len(self.t) - 1)
        self.cache = {}
        return self

    def predict(self, t_future):
        from sklearn.ensemble import HistGradientBoostingRegressor

        tf = np.atleast_1d(np.asarray(t_future, float))
        out = np.full((len(tf), len(QUANTILES)), np.nan)
        for k, h in enumerate(tf - self.t0):
            h = float(round(h))
            if h not in self.cache:
                X, z, _ = training_pairs(self.t, self.y, h, self.t0)
                if len(z) < self.min_pairs:
                    self.cache[h] = None
                else:
                    qs = []
                    for q in QUANTILES:
                        m = HistGradientBoostingRegressor(loss="quantile", quantile=float(q), max_iter=self.max_iter,
                                                          learning_rate=0.05, max_depth=3, min_samples_leaf=8,
                                                          random_state=self.seed)
                        m.fit(X, z)
                        qs.append(m.predict(self.f0[None, :])[0])
                    self.cache[h] = self.f0[0] + np.sort(qs)  # sorting removes quantile crossing
            if self.cache[h] is not None:
                out[k] = self.cache[h]
        return out


def default_models(seed: int = 0) -> list:
    return [Persistence(), LinearTrend(), LinearTrend(2000.0), KalmanTrend(), GPTrend(seed),
            ParticleFilterLaw("linear", seed=seed), ParticleFilterLaw("exponential", seed=seed),
            ParticleFilterLaw("logarithmic", seed=seed), QuantileGBM(seed)]


# --- protocol ------------------------------------------------------------------------------------

def origins(series: pd.DataFrame, step_h: float = 500.0, min_train_h: float = 500.0, min_points: int = 10) -> np.ndarray:
    """Forecast origins every step_h hours, each with at least min_train_h hours and min_points points in its regime."""
    out = []
    for reg, g in series.groupby("regime"):
        t = g["time_h"].to_numpy()
        for t0 in np.arange(t[0] + min_train_h, t[-1], step_h):
            if (t <= t0).sum() >= min_points:
                out.append(float(t[t <= t0][-1]))  # origin = time of the last point seen
    return np.array(sorted(set(out)))


def train_slice(series: pd.DataFrame, t0: float, reset: bool = True):
    """Points a model may see at origin t0: t <= t0, same regime if reset."""
    s = series[series["time_h"] <= t0]
    if reset:
        reg = int(series.loc[series["time_h"] <= t0, "regime"].iloc[-1])
        s = s[s["regime"] == reg]
    return s["time_h"].to_numpy(float), s["dv_mV"].to_numpy(float)


def rolling_forecasts(series: pd.DataFrame, models: list, t_origins, horizons=HORIZONS_H, reset: bool = True,
                      same_regime_target: bool = True) -> pd.DataFrame:
    """Long table: one row per model, origin and horizon with the quantiles and the observed target."""
    t_all = series["time_h"].to_numpy(float)
    y_all = series["dv_mV"].to_numpy(float)
    reg_all = series["regime"].to_numpy(int)
    rows = []
    for t0 in t_origins:
        t_tr, y_tr = train_slice(series, t0, reset)
        reg0 = int(reg_all[t_all <= t0][-1])
        hs = np.asarray(horizons, float)
        targets = nearest_target(t_all, y_all, t0 + hs)
        t_reg = nearest_target(t_all, reg_all.astype(float), t0 + hs)
        if same_regime_target:
            targets = np.where(t_reg == reg0, targets, np.nan)
        for m in models:
            m.fit(t_tr, y_tr)
            q = m.predict(t0 + hs)
            for h, tg, qq in zip(hs, targets, q):
                rows.append({"model": m.name, "origin_h": t0, "horizon_h": h, "regime": reg0,
                             "n_train": len(t_tr), "target_mV": tg, **{f"q{int(round(p * 100)):02d}": v for p, v in zip(QUANTILES, qq)}})
    return pd.DataFrame(rows)


def score(fc: pd.DataFrame, total_drift_mV: float | None = None) -> pd.DataFrame:
    """Error and coverage per model and horizon (rows with an observed target and a forecast)."""
    d = fc.dropna(subset=["target_mV", "q50"]).copy()
    d["err"] = d["q50"] - d["target_mV"]
    for lev, (lo, hi) in zip(LEVELS, (("q25", "q75"), ("q10", "q90"), ("q05", "q95"))):
        inside = (d["target_mV"] >= d[lo]) & (d["target_mV"] <= d[hi])
        d[f"in_{int(lev * 100)}"] = inside.where(d[lo].notna()).astype(float)  # no interval, no hit and no miss
    d["width_90"] = d["q95"] - d["q05"]
    g = d.groupby(["model", "horizon_h"])
    out = g.agg(n=("err", "size"), mae_mV=("err", lambda e: np.mean(np.abs(e))),
                rmse_mV=("err", lambda e: np.sqrt(np.mean(e**2))), bias_mV=("err", "mean"),
                cover_50=("in_50", "mean"), cover_80=("in_80", "mean"), cover_90=("in_90", "mean"),
                width_90_mV=("width_90", "mean")).reset_index()
    if total_drift_mV:
        out["mae_rel_drift"] = out["mae_mV"] / total_drift_mV
    return out


def common_set(fc: pd.DataFrame, without: tuple = ()) -> pd.DataFrame:
    """Rows of the (origin, horizon) pairs where every model gave a forecast and the target is observed. A model that
    needs a longer history than the others removes the early origins for all of them: name it in `without`."""
    d = fc.dropna(subset=["target_mV", "q50"])
    d = d[~d["model"].isin(without)]
    n = d.groupby(["origin_h", "horizon_h"])["model"].nunique()
    keep = n[n == d["model"].nunique()].index
    return d.set_index(["origin_h", "horizon_h"]).loc[keep].reset_index()


def bootstrap_mae(fc: pd.DataFrame, n_boot: int = 2000, seed: int = 0, level: float = 0.9) -> pd.DataFrame:
    """Percentile interval of the MAE per model and horizon, resampling forecast origins. Origins closer than the
    horizon share part of their targets, so these intervals are approximate: resampling blocks of origins changed
    their width by a factor of 0.7 to 1.3 on DB1."""
    rng = np.random.default_rng(seed)
    d = fc.dropna(subset=["target_mV", "q50"])
    rows = []
    for (m, h), g in d.groupby(["model", "horizon_h"]):
        e = np.abs(g["q50"].to_numpy() - g["target_mV"].to_numpy())
        b = np.abs(e[rng.integers(0, len(e), (n_boot, len(e)))]).mean(axis=1)
        lo, hi = np.quantile(b, [(1 - level) / 2, (1 + level) / 2])
        rows.append({"model": m, "horizon_h": h, "mae_lo_mV": lo, "mae_hi_mV": hi})
    return pd.DataFrame(rows)


def paired_difference(fc: pd.DataFrame, reference: str = "persistence", n_boot: int = 2000, seed: int = 0,
                      level: float = 0.9) -> pd.DataFrame:
    """MAE of each model minus that of `reference` on the same origins, per horizon, with a percentile interval over
    resampled origins (negative = better than the reference), and the number of origins where the model is closer."""
    rng = np.random.default_rng(seed)
    d = common_set(fc)
    d = d.assign(e=(d["q50"] - d["target_mV"]).abs())
    rows = []
    for h, g in d.groupby("horizon_h"):
        e = g.pivot(index="origin_h", columns="model", values="e")
        i = rng.integers(0, len(e), (n_boot, len(e)))
        for m in e.columns.drop(reference):
            x = (e[m] - e[reference]).to_numpy()
            lo, hi = np.quantile(x[i].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
            rows.append({"horizon_h": h, "model": m, "n": len(e), "diff_mV": float(x.mean()), "lo_mV": float(lo),
                         "hi_mV": float(hi), "n_better": int((x < 0).sum())})
    return pd.DataFrame(rows)


def fan(series: pd.DataFrame, model, t_origins, horizon_h: float = 2000.0, step_h: float = 50.0) -> pd.DataFrame:
    """Forecast quantiles of one model on a dense grid from each origin (for panel a of `figures_monitoring.figure_forecast`)."""
    t_all = series["time_h"].to_numpy(float)
    rows = []
    for t0g in t_origins:
        t0 = float(t_all[t_all <= t0g][-1])
        t_tr, y_tr = train_slice(series, t0)
        model.fit(t_tr, y_tr)
        tg = t0 + np.arange(0.0, horizon_h + step_h, step_h)
        q = model.predict(tg)
        rows.append(pd.DataFrame({"origin_h": t0, "time_h": tg, **{f"q{int(round(p * 100)):02d}": q[:, i]
                                                                   for i, p in enumerate(QUANTILES)}}))
    return pd.concat(rows, ignore_index=True)


def coverage_curve(fc: pd.DataFrame, min_horizon_h: float = 0.0) -> pd.DataFrame:
    """Observed coverage of the 50, 80 and 90 % intervals, pooled over horizons >= min_horizon_h. Forecasts without
    an interval (persistence with fewer than 5 past errors) are left out."""
    d = fc.dropna(subset=["target_mV", "q50"])
    d = d[d["horizon_h"] >= min_horizon_h]
    rows = []
    for lev, (lo, hi) in zip(LEVELS, (("q25", "q75"), ("q10", "q90"), ("q05", "q95"))):
        k = d[lo].notna() & d[hi].notna()
        inside = ((d["target_mV"] >= d[lo]) & (d["target_mV"] <= d[hi]))[k]
        for name, v in inside.groupby(d["model"][k]):
            rows.append({"model": name, "nominal": lev, "observed": float(v.mean()), "n": int(v.size)})
    return pd.DataFrame(rows)


# --- remaining useful life ------------------------------------------------------------------------

def threshold_crossings(t, y, threshold: float, k: int = 5) -> dict:
    """Times where the centred median of k points goes above / below the threshold (first up = true EoL). Centred,
    because the date is set afterwards, not by an alarm: a trailing median would give it (k - 1) / 2 points late."""
    t = np.asarray(t, float)
    med = pd.Series(np.asarray(y, float)).rolling(k, center=True, min_periods=k).median().to_numpy()
    above = med >= threshold
    up = [float(t[i]) for i in range(1, len(t)) if above[i] and not above[i - 1]]
    down = [float(t[i]) for i in range(1, len(t)) if not above[i] and above[i - 1] and np.isfinite(med[i])]
    return {"eol_h": up[0] if up else np.inf, "up_h": up, "down_h": down}


def predicted_eol(model, t0: float, threshold: float, grid_h: float = RUL_GRID_H, max_h: float = RUL_MAX_H) -> dict:
    """First time the forecast median (and the 5 % / 95 % quantiles) reach the threshold; inf if never."""
    tg = t0 + np.arange(grid_h, max_h + grid_h, grid_h)
    q = model.predict(tg)

    def first(col):
        hit = np.nonzero(q[:, col] >= threshold)[0]
        return float(tg[hit[0]]) if len(hit) else np.inf

    return {"eol_q50_h": first(3), "eol_early_h": first(6), "eol_late_h": first(0)}


def rul_table(series: pd.DataFrame, models: list, thresholds=THRESHOLDS_MV, step_h: float = 250.0,
              alpha: float = 0.2, min_train_h: float = 500.0) -> pd.DataFrame:
    """Predicted vs true RUL at origins before each true EoL (first regime only: every threshold is crossed in it)."""
    t, y = series["time_h"].to_numpy(float), series["dv_mV"].to_numpy(float)
    rows = []
    for thr in thresholds:
        eol = threshold_crossings(t, y, thr)["eol_h"]
        if not np.isfinite(eol):
            continue
        r0 = series[series["regime"] == int(series.loc[series["time_h"] <= eol, "regime"].iloc[-1])]
        t_last = np.nan
        for t0g in np.arange(r0["time_h"].iloc[0] + min_train_h, eol, step_h):
            t0 = float(t[t <= t0g][-1])
            if t0 == t_last:  # a gap in the record: the same last point again, the same forecast
                continue
            t_last = t0
            t_tr, y_tr = train_slice(series, t0)
            if len(t_tr) < 10:
                continue
            for m in models:
                if not getattr(m, "extrapolates", True):
                    continue
                m.fit(t_tr, y_tr)
                p = predicted_eol(m, t0, thr)
                true_rul = eol - t0
                pred = p["eol_q50_h"] - t0
                rows.append({"model": m.name, "threshold_mV": thr, "origin_h": t0, "true_eol_h": eol,
                             "true_rul_h": true_rul, "pred_rul_h": pred,
                             "pred_rul_early_h": p["eol_early_h"] - t0, "pred_rul_late_h": p["eol_late_h"] - t0,
                             "rel_error": (pred - true_rul) / true_rul,
                             "within_alpha": bool(abs(pred - true_rul) <= alpha * true_rul),
                             "in_band": bool(p["eol_early_h"] <= eol <= p["eol_late_h"])})
    return pd.DataFrame(rows)


def rul_summary(rul: pd.DataFrame) -> pd.DataFrame:
    """Scores per model and threshold. A forecast that never reaches the threshold counts as an infinite error, so the
    median error is infinite when that happens for half of the origins or more."""
    g = rul.groupby(["model", "threshold_mV"])
    return g.agg(n=("rel_error", "size"), alpha_lambda_acc=("within_alpha", "mean"),
                 median_abs_rel_error=("rel_error", lambda e: float(np.median(np.abs(e)))),
                 share_late=("rel_error", lambda e: float(np.mean(e > 0))),
                 share_never=("pred_rul_h", lambda p: float(np.mean(~np.isfinite(p)))),
                 band_coverage=("in_band", "mean")).reset_index()


def predicted_dates(rul: pd.DataFrame, model: str, threshold: float) -> pd.DataFrame:
    """Predicted date of a threshold against the date of the forecast (h), with the ends of the 90 % band and the
    distance to the date on which it was reached (negative = the forecast is too early)."""
    r = rul[(rul.model == model) & (rul.threshold_mV == threshold)].sort_values("origin_h")
    d = pd.DataFrame({"origin_h": r.origin_h, "true_h": r.true_eol_h, "date_h": r.origin_h + r.pred_rul_h,
                      "early_h": r.origin_h + r.pred_rul_early_h, "late_h": r.origin_h + r.pred_rul_late_h})
    d["off_h"] = d.date_h - d.true_h
    d["band_h"] = d.late_h - d.early_h
    return d.reset_index(drop=True)


# --- right vs wrong evaluation ----------------------------------------------------------------------

def wrong_vs_right(series: pd.DataFrame, split_h: float = 8000.0, end_h: float = 13608.0, seed: int = 0) -> pd.DataFrame:
    """Same gradient-boosting model under one wrong choice at a time, with persistence next to it.

    Right setting: chronological split at split_h (train targets observed before split_h, test origins after
    split_h), causal features, no time input, 500 h horizon. Data: first regime, break-in out.
    The model predicts the change from the current level (trees cannot extrapolate a drifting level); the
    last row shows what happens when it predicts the level itself. Scores are on the level (mV), as papers report.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold

    s = series[(series["regime"] == 0) & (series["time_h"] < end_h)]
    t, y_raw = s["time_h"].to_numpy(float), s["dv_mV"].to_numpy(float)

    def dataset(h, centred, with_time):
        y = (pd.Series(y_raw).rolling(9, center=True, min_periods=1).median().to_numpy() if centred else y_raw)
        X, z, ti, pers = [], [], [], []
        for i in range(len(t)):
            target = nearest_target(t, y, t[i] + h)[0] if h > 0 else np.nan
            if h == 0:  # one step: the next loop
                if i + 1 >= len(t):
                    continue
                target = y[i + 1]
            if not np.isfinite(target):
                continue
            f = lag_features(t, y, i)
            if with_time:
                f = np.append(f, t[i])
            X.append(f)
            z.append(target)
            ti.append(t[i])
            pers.append(f[0])
        return np.array(X), np.array(z), np.array(ti), np.array(pers)

    settings = [
        ("right: chronological, causal, no time, 500 h", dict(h=500.0, centred=False, with_time=False, split="chrono")),
        ("random split instead of chronological", dict(h=500.0, centred=False, with_time=False, split="random")),
        ("time as an input", dict(h=500.0, centred=False, with_time=True, split="chrono")),
        ("centred smoothing before the split", dict(h=500.0, centred=True, with_time=False, split="chrono")),
        ("one step (next loop) instead of 500 h", dict(h=0.0, centred=False, with_time=False, split="chrono")),
        ("all four wrong together", dict(h=0.0, centred=True, with_time=True, split="random")),
        ("right, but the level itself as the target", dict(h=500.0, centred=False, with_time=False, split="chrono",
                                                            absolute=True)),
    ]
    rows = []
    for label, cfg in settings:
        X, z, ti, pers = dataset(cfg["h"], cfg["centred"], cfg["with_time"])
        h_eff = cfg["h"] if cfg["h"] > 0 else 50.0
        if cfg["split"] == "chrono":
            folds = [(np.nonzero(ti + h_eff + MATCH_H <= split_h)[0], np.nonzero(ti >= split_h)[0])]
        else:
            folds = list(KFold(5, shuffle=True, random_state=seed).split(X))
        pred, true, base = [], [], []
        for tr, te in folds:
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=8,
                                              random_state=seed)
            offset = 0.0 if cfg.get("absolute") else pers
            m.fit(X[tr], (z - offset)[tr] if np.ndim(offset) else z[tr])
            pred.append(m.predict(X[te]) + (offset[te] if np.ndim(offset) else 0.0))
            true.append(z[te])
            base.append(pers[te])
        pred, true, base = map(np.concatenate, (pred, true, base))
        rows.append({"setting": label, "n_test": len(true),
                     "model_mae_mV": mean_absolute_error(true, pred), "model_r2": r2_score(true, pred),
                     "persistence_mae_mV": mean_absolute_error(true, base), "persistence_r2": r2_score(true, base)})
    return pd.DataFrame(rows)


def split_date_range(series: pd.DataFrame, splits=(5000.0, 6000.0, 7000.0, 8000.0, 9000.0, 10000.0),
                     end_h: float = 13608.0, seed: int = 0) -> pd.DataFrame:
    """`wrong_vs_right` repeated over several dates of the chronological split: one row per setting and date.

    A single date is one draw: the scores of the honest rows move with it, those of the random split do not."""
    return pd.concat([wrong_vs_right(series, split_h=s, end_h=end_h, seed=seed).assign(split_h=s) for s in splits],
                     ignore_index=True)
