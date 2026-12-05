"""Delay-hours model for late-delivery risk.

Stage 1 - expected transit hours.  A weighted ridge regression of the actual transit hours on additive
drivers (planned hours, lane, carrier, weather, congestion).  EDA showed the mean is additive in hours:
boosted trees find nothing in its residual.

Stage 2 - noise.  actual = B*(1 + g) + D with transit part B = b1*(P - p0), g ~ Normal(0, c^2) and a delay
D ~ Gamma(mean = mu - B, scale = theta).  The shipment is late when the delay exceeds what the plan leaves:
P(late) = P(B*g + D > P - B), evaluated by averaging the gamma survival function over the normal noise.

Prediction needs numpy/scipy only; every fitted quantity is a plain array.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.special import gammaincc
from scipy.stats import norm

SERVICES = ["Economy", "Standard", "Expedited"]
DESTS = ["Urban", "Suburban", "Rural"]
CONDITIONS = [("DCBacklogShipments", "backlog"), ("DCUtilizationPct", "util"), ("CarrierCapacityUtilizationPct", "cap"), ("RouteTrafficIndex", "traffic")]
LINEAR = ["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]
CAP_KNOTS = (80.0, 85.0, 90.0)
_ZN = norm.ppf((np.arange(64) + 0.5) / 64.0)   # equal-probability nodes of the standard normal
DELAY_FLOOR = 0.5                              # hours; keeps the gamma shape positive


def design_matrix(X: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """Additive design for expected transit hours. Column set is fixed by the training category lists."""
    c: dict[str, np.ndarray] = {}
    P = X["PlannedTransitHours"].to_numpy(dtype=float)
    dist = X["DistanceKm"].to_numpy(dtype=float)
    k = X["PlannedTransferCount"].to_numpy(dtype=float)
    svc = X["ServiceLevel"].astype(object).to_numpy()
    dest = X["DestinationType"].astype(object).to_numpy()
    for s in SERVICES[1:]:
        ind = (svc == s).astype(float)
        c[f"svc_{s}"] = ind
        c[f"svc_{s}_x_km"] = ind * dist
        c[f"svc_{s}_x_transfers"] = ind * k
    c["km"] = dist
    c["transfers"] = k
    for s in SERVICES:
        for d in DESTS:
            if (s, d) != (SERVICES[0], DESTS[2]):
                c[f"svc_{s}_dest_{d}"] = ((svc == s) & (dest == d)).astype(float)
    c["planned_hours"] = P
    for col, pre in (("CarrierID", "carrier"), ("RouteID", "route"), ("ForecastWeatherSeverity", "severity")):
        v = X[col].astype(object).to_numpy()
        for lev in categories[col][1:]:
            c[f"{pre}_{lev}"] = (v == lev).astype(float)
    for col in LINEAR:
        c[col] = X[col].to_numpy(dtype=float)
    dow = X["dispatch_dow"].to_numpy(dtype=float)
    for dd in range(1, 7):
        c[f"dow_{dd}"] = (dow == dd).astype(float)
    cap = X["CarrierCapacityUtilizationPct"].to_numpy(dtype=float)
    for kn in CAP_KNOTS:
        c[f"cap_over_{int(kn)}"] = np.maximum(cap - kn, 0.0)
    for col, name in CONDITIONS:
        c[f"planned_days_x_{name}"] = P / 24.0 * X[col].to_numpy(dtype=float)
    return pd.DataFrame(c, index=X.index)


def late_probability(mu, planned, b1, p0, c, theta):
    """P(actual > planned) under the Normal + Gamma noise model."""
    mu = np.asarray(mu, dtype=float)
    planned = np.asarray(planned, dtype=float)
    B = b1 * np.maximum(planned - p0, 1.0)
    kappa = np.maximum(mu - B, DELAY_FLOOR) / theta
    x = ((planned - B)[:, None] - (c * B)[:, None] * _ZN[None, :]) / theta   # delay, in scale units, needed to be late
    sf = np.where(x <= 0, 1.0, gammaincc(kappa[:, None], np.maximum(x, 1e-12)))
    return sf.mean(axis=1)


def _noise_moments(r, fit, planned, grid_b1=(0.50, 0.55, 0.60, 0.65, 0.70), grid_p0=(0.0, 3.0, 6.0, 9.0, 12.0)):
    """Start values: choose the transit share and (c, theta) by Gaussian quasi-likelihood of squared residuals."""
    best = None
    r2 = r ** 2
    w0 = 1.0 / (40.0 + (0.09 * planned) ** 2)
    for b1 in grid_b1:
        for p0 in grid_p0:
            B = b1 * np.maximum(planned - p0, 1.0)
            A = np.column_stack([B ** 2, np.maximum(fit - B, DELAY_FLOOR)])
            (c2, th), _ = nnls(A * w0[:, None], r2 * w0)
            v = np.maximum(A @ np.array([c2, th]), 1e-3)
            ql = float(np.mean(np.log(v) + r2 / v))
            if best is None or ql < best[0]:
                best = (ql, b1, p0, float(np.sqrt(max(c2, 1e-6))), float(max(th, 1e-3)))
    return best[1:]


def _noise_refine(fit, planned, late, start, n_sub=30000, seed=0):
    """Polish (b1, p0, c, theta) on the late / on-time log-loss of a training subsample."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(fit), min(n_sub, len(fit)), replace=False)
    f_s, p_s, y_s = fit[idx], planned[idx], late[idx]

    def nll(v):
        b1, p0, lc, lth = v
        if not (0.3 < b1 < 0.9 and -5.0 < p0 < 20.0):
            return 1e6
        q = np.clip(late_probability(f_s, p_s, b1, p0, np.exp(lc), np.exp(lth)), 1e-6, 1 - 1e-6)
        return float(-np.mean(y_s * np.log(q) + (1 - y_s) * np.log(1 - q)))

    x0 = np.array([start[0], start[1], np.log(start[2]), np.log(start[3])])
    res = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 2e-3, "fatol": 2e-6, "maxfev": 300})
    b1, p0, lc, lth = res.x
    return {"b1": float(b1), "p0": float(p0), "c": float(np.exp(lc)), "theta": float(np.exp(lth)), "train_logloss": float(res.fun)}


class DelayHoursModel:
    def __init__(self, categories: dict, alpha: float = 1.0):
        self.categories = {k: list(v) for k, v in categories.items()}
        self.alpha = alpha

    # ------------------------------------------------------------------------------------------
    def _z(self, X):
        D = design_matrix(X, self.categories)
        return (D[self.columns].to_numpy(dtype=float) - self.center) / self.scale

    def fit(self, X: pd.DataFrame, actual_hours, late):
        from sklearn.linear_model import Ridge

        D = design_matrix(X, self.categories)
        self.columns = list(D.columns)
        self.center = D.mean().to_numpy(dtype=float)
        self.scale = D.std().replace(0, 1).to_numpy(dtype=float)
        Z = (D.to_numpy(dtype=float) - self.center) / self.scale
        P = X["PlannedTransitHours"].to_numpy(dtype=float)
        a = np.asarray(actual_hours, dtype=float)
        y = np.asarray(late, dtype=int)
        m = Ridge(alpha=self.alpha).fit(Z, a, sample_weight=1.0 / (40.35 + (0.0923 * P) ** 2))
        fit = m.predict(Z)
        b1, p0, c, th = _noise_moments(a - fit, fit, P)
        B = b1 * np.maximum(P - p0, 1.0)
        v = (c * B) ** 2 + th * np.maximum(fit - B, DELAY_FLOOR)       # model-implied variance -> efficient weights
        m = Ridge(alpha=self.alpha).fit(Z, a, sample_weight=1.0 / v)
        fit = m.predict(Z)
        self.coef = m.coef_.astype(float)
        self.intercept = float(m.intercept_)
        self.noise = _noise_refine(fit, P, y, _noise_moments(a - fit, fit, P))
        self.train_rmse = float(np.sqrt(np.mean((a - fit) ** 2)))
        self.train_r2 = float(1 - np.sum((a - fit) ** 2) / np.sum((a - a.mean()) ** 2))
        return self

    def predict_hours(self, X: pd.DataFrame) -> np.ndarray:
        return self._z(X) @ self.coef + self.intercept

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n = self.noise
        return late_probability(self.predict_hours(X), X["PlannedTransitHours"].to_numpy(dtype=float), n["b1"], n["p0"], n["c"], n["theta"])

    def coefficients(self) -> pd.Series:
        """Coefficients in hours per original unit of each design column."""
        return pd.Series(self.coef / self.scale, index=self.columns)

    # ------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"categories": self.categories, "alpha": self.alpha, "columns": self.columns, "center": self.center, "scale": self.scale, "coef": self.coef,
                "intercept": self.intercept, "noise": self.noise, "train_rmse": self.train_rmse, "train_r2": self.train_r2}

    @classmethod
    def from_dict(cls, d: dict) -> "DelayHoursModel":
        m = cls(d["categories"], d["alpha"])
        for k in ("columns", "center", "scale", "coef", "intercept", "noise", "train_rmse", "train_r2"):
            setattr(m, k, d[k])
        return m
