"""Normal + Gamma noise model for transit hours.

actual = B * (1 + g) + D,   g ~ N(0, c^2),   D ~ Gamma(shape = delta / theta, scale = theta)
B = b1 * (P - p0)  (transit part),  delta = mu_hat - B  (expected delay hours),  mu_hat from the additive WLS model.
P(late) = P(B*g + D > P - B), evaluated by integrating the normal tail over quantile nodes of the gamma delay.
"""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.special import gammaincc, gammaincinv, ndtr
from scipy.stats import norm
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import forward_chaining, summarize, week_blocks  # noqa: E402

pd.set_option("display.width", 260)
C = ROOT + "out/cache/"
OUT = ROOT + "out/preds/"
X = pd.read_parquet(C + "Xtr.parquet")
meta = pd.read_parquet(C + "meta_tr.parquet")
a = meta.actual_h.to_numpy()
y = meta.LateDelivery.to_numpy()
P = meta.PlannedTransitHours.to_numpy(dtype=float)
t = meta.ScheduledDispatchDateTime
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
SCHEMES = {"wb": list(week_blocks(t)), "fc": list(forward_chaining(t))}
wt = 1.0 / (40.35 + (0.0923 * P) ** 2)


def dm(cols, drop_first=True):
    return pd.get_dummies(X[cols], dtype=float, drop_first=drop_first)


def h(s, k):
    return np.maximum(s - k, 0.0)


def std(Z):
    Z = Z.astype(float)
    return ((Z - Z.mean()) / Z.std().replace(0, 1)).to_numpy()


svc = dm(["ServiceLevel"])
k = X.PlannedTransferCount.astype(float)
cap, tr, util, bl = X.CarrierCapacityUtilizationPct, X.RouteTrafficIndex, X.DCUtilizationPct, X.DCBacklogShipments
main = pd.concat([svc, svc.mul(X.DistanceKm, axis=0).add_suffix("_x_dist"), svc.mul(k, axis=0).add_suffix("_x_k"),
                  X[["DistanceKm", "PlannedTransferCount"]].astype(float), pd.get_dummies(X.ServiceLevel.astype(str) + "_" + X.DestinationType.astype(str), dtype=float, drop_first=True),
                  pd.Series(P, name="P"), dm(["CarrierID"]), dm(["RouteID"]), dm(["ForecastWeatherSeverity"]),
                  X[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]].astype(float),
                  pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True),
                  pd.DataFrame({"c80": h(cap, 80), "c85": h(cap, 85), "c90": h(cap, 90)}),
                  pd.DataFrame({"backlog": bl, "util": util, "cap": cap, "traffic": tr}).mul(P / 24.0, axis=0).add_prefix("P_")], axis=1)
Z = std(main)
U = (np.arange(48) + 0.5) / 48.0   # equal-probability nodes for the gamma delay


def fit_noise(r, mu, Ptr, grid_b1=(0.50, 0.55, 0.60, 0.65, 0.70), grid_p0=(0.0, 3.0, 6.0, 9.0, 12.0), dmin=0.5):
    """Pick the transit share (b1, p0) and (c, theta) by Gaussian quasi-likelihood of the squared residuals."""
    best = None
    r2 = r ** 2
    for b1 in grid_b1:
        for p0 in grid_p0:
            B = b1 * np.maximum(Ptr - p0, 1.0)
            d = np.maximum(mu - B, dmin)
            A = np.column_stack([B ** 2, d])
            w0 = 1.0 / (40.0 + (0.09 * Ptr) ** 2)
            (c2, th), _ = nnls(A * w0[:, None], r2 * w0)
            v = np.maximum(A @ np.array([c2, th]), 1e-3)
            ql = float(np.mean(np.log(v) + r2 / v))
            if best is None or ql < best[0]:
                best = (ql, b1, p0, float(np.sqrt(c2)), float(th))
    return best


ZN = norm.ppf((np.arange(64) + 0.5) / 64.0)   # equal-probability nodes of the standard normal


def p_late(mu, Pv, b1, p0, c, theta, dmin=0.5):
    """P(B*g + D > P - B): average the gamma survival function over the normal transit noise."""
    B = b1 * np.maximum(Pv - p0, 1.0)
    d = np.maximum(mu - B, dmin)
    kappa = d / theta
    x = ((Pv - B)[:, None] - (c * B)[:, None] * ZN[None, :]) / theta     # delay (in scale units) needed to be late
    sf = np.where(x <= 0, 1.0, gammaincc(kappa[:, None], np.maximum(x, 1e-12)))
    return sf.mean(axis=1)


def p_late_slow(mu, Pv, b1, p0, c, theta, dmin=0.5, n=4000):
    U_ = (np.arange(n) + 0.5) / n
    B = b1 * np.maximum(Pv - p0, 1.0)
    d = np.maximum(mu - B, dmin)
    D = theta * gammaincinv((d / theta)[:, None], U_[None, :])
    return (1.0 - ndtr(((Pv - B)[:, None] - D) / np.maximum(c * B, 1e-6)[:, None])).mean(axis=1)


def refine_noise(mu, Ptr, ytr, start, n_sub=30000, seed=0):
    """Polish (b1, p0, c, theta) by minimising the late/on-time log-loss on a training subsample."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(mu), min(n_sub, len(mu)), replace=False)
    mu_s, P_s, y_s = mu[idx], Ptr[idx], ytr[idx]

    def nll(v):
        b1, p0, lc, lth = v
        if not (0.3 < b1 < 0.9 and -5 < p0 < 20):
            return 1e6
        p = np.clip(p_late(mu_s, P_s, b1, p0, np.exp(lc), np.exp(lth)), 1e-6, 1 - 1e-6)
        return float(-np.mean(y_s * np.log(p) + (1 - y_s) * np.log(1 - p)))
    x0 = np.array([start[0], start[1], np.log(start[2]), np.log(start[3])])
    res = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 2e-3, "fatol": 2e-6, "maxfev": 260})
    b1, p0, lc, lth = res.x
    return float(b1), float(p0), float(np.exp(lc)), float(np.exp(lth)), float(res.fun)


def ecdf_n0(itr, iva, r, tau, Ws):
    vm = Ridge(alpha=10.0).fit(Ws[itr], np.log(r ** 2 + 1.0))
    s_tr, s_va = np.exp(0.5 * vm.predict(Ws[itr])), np.exp(0.5 * vm.predict(Ws[iva]))
    pv = np.empty(iva.sum())
    for lo_, hi_ in zip([0, 30, 54, 84], [30, 54, 84, 1e9]):
        ma, mb = (P[itr] >= lo_) & (P[itr] < hi_), (P[iva] >= lo_) & (P[iva] < hi_)
        zs = np.sort((r / s_tr)[ma])
        pv[mb] = 1.0 - np.searchsorted(zs, (tau / s_va)[mb], side="right") / (len(zs) + 1.0)
    return pv


Wd = pd.concat([pd.DataFrame({"P": P / 60.0, "sqrtP": np.sqrt(P), "logP": np.log(P), "k": k}), dm(["ServiceLevel", "DestinationType", "ForecastWeatherSeverity"]), X.HolidayDemandPeriod.astype(float)], axis=1)
Ws = std(Wd)
_i = np.random.default_rng(0).choice(len(P), 400, replace=False)
_mu = 0.6 * P[_i] + np.random.default_rng(1).uniform(0, 15, 400)
print("quadrature check: max abs diff vs 4000-node reference = %.5f" % np.abs(p_late(_mu, P[_i], 0.55, 9.0, 0.12, 3.0) - p_late_slow(_mu, P[_i], 0.55, 9.0, 0.12, 3.0)).max(), flush=True)
rows = []
for scheme, folds in SCHEMES.items():
    pg, pn, pm, mu_all = np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), np.nan)
    for fname, itr, iva in folds:
        m = Ridge(alpha=1.0).fit(Z[itr], a[itr], sample_weight=wt[itr])
        fit_tr = m.predict(Z[itr])
        r = a[itr] - fit_tr
        mu = m.predict(Z[iva])
        ql, b1, p0, c, th = fit_noise(r, fit_tr, P[itr])
        # one reweighting pass: weights = 1 / model-implied variance
        B_tr = b1 * np.maximum(P[itr] - p0, 1.0)
        v_tr = (c * B_tr) ** 2 + th * np.maximum(fit_tr - B_tr, 0.5)
        m = Ridge(alpha=1.0).fit(Z[itr], a[itr], sample_weight=1.0 / v_tr)
        fit_tr = m.predict(Z[itr])
        r = a[itr] - fit_tr
        mu = m.predict(Z[iva])
        ql, b1, p0, c, th = fit_noise(r, fit_tr, P[itr])
        pm[iva] = p_late(mu, P[iva], b1, p0, c, th)
        b1, p0, c, th, nl = refine_noise(fit_tr, P[itr], y[itr], (b1, p0, c, th))
        pg[iva] = p_late(mu, P[iva], b1, p0, c, th)
        ql = nl
        pn[iva] = ecdf_n0(itr, iva, r, P[iva] - mu, Ws)
        mu_all[iva] = mu
        print("%s %-6s noise fit: b1=%.2f p0=%.1f c=%.4f theta=%.3f ql=%.4f" % (scheme, fname, b1, p0, c, th, ql), flush=True)
    for name, p in (("gamma-normal refined", pg), ("gamma-normal moments", pm), ("ecdf N0", pn)):
        ok = ~np.isnan(p)
        p_ = np.clip(p, 1e-4, 1 - 1e-4)
        s, sh = summarize(y[ok], p_[ok]), summarize(y[ok & hol], p_[ok & hol])
        rows.append({"noise": name, "scheme": scheme, "auc": s["auc"], "ap": s["ap"], "f1": s["best_f1"], "ll": s["logloss"], "f1@ef1": s["f1_at_ef1_thr"], "mean_p": s["mean_p"], "base": s["base_rate"],
                     "hol_auc": sh["auc"], "hol_ap": sh["ap"], "hol_f1": sh["best_f1"], "hol_ll": sh["logloss"], "hol_f1@ef1": sh["f1_at_ef1_thr"], "hol_mean_p": sh["mean_p"], "hol_base": sh["base_rate"]})
    np.save(OUT + "gn2_%s.npy" % scheme, pg)
    np.save(OUT + "gn2_mu_%s.npy" % scheme, mu_all)
    if scheme == "wb":
        print("calibration of gamma-normal by planned-hours band:")
        for lo_, hi_ in zip([0, 30, 54, 84], [30, 54, 84, 1e9]):
            m_ = (P >= lo_) & (P < hi_)
            print("  [%g, %g): pred %.4f actual %.4f | ecdf pred %.4f" % (lo_, hi_, pg[m_].mean(), y[m_].mean(), pn[m_].mean()))
        dec = pd.qcut(pg, 10)
        print(pd.DataFrame({"pred": pd.Series(pg).groupby(dec, observed=True).mean(), "actual": pd.Series(y).groupby(dec, observed=True).mean()}).round(4).T.to_string())
print(pd.DataFrame(rows).round(4).to_string(index=False))
