"""Noise-model comparison for the additive hours model.

Mean: WLS main effects.  P(late) = P(residual > buffer), buffer = planned hours - predicted hours.
Compared: location-scale + empirical CDF, distribution regression (one logit per threshold),
threshold-augmented boosted survival model, and a direct classifier on the predicted buffer.
"""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import forward_chaining, summarize, week_blocks  # noqa: E402

pd.set_option("display.width", 250)
C = ROOT + "out/cache/"
OUT = ROOT + "out/preds/"
X = pd.read_parquet(C + "Xtr.parquet")
meta = pd.read_parquet(C + "meta_tr.parquet")
a = meta.actual_h.to_numpy()
y = meta.LateDelivery.to_numpy()
P = meta.PlannedTransitHours.to_numpy(dtype=float)
t = meta.ScheduledDispatchDateTime
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
which = sys.argv[1:] or ["N0", "DR", "N3", "N4"]


def dm(cols, drop_first=True):
    return pd.get_dummies(X[cols], dtype=float, drop_first=drop_first)


def std(Z):
    Z = Z.astype(float)
    return ((Z - Z.mean()) / Z.std().replace(0, 1)).to_numpy()


svc = dm(["ServiceLevel"])
main = pd.concat([svc, svc.mul(X.DistanceKm, axis=0).add_suffix("_x_dist"), svc.mul(X.PlannedTransferCount, axis=0).add_suffix("_x_k"),
                  X[["DistanceKm", "PlannedTransferCount"]].astype(float), pd.get_dummies(X.ServiceLevel.astype(str) + "_" + X.DestinationType.astype(str), dtype=float, drop_first=True),
                  pd.Series(P, name="P"), dm(["CarrierID"]), dm(["RouteID"]), dm(["ForecastWeatherSeverity"]),
                  X[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]].astype(float),
                  pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True)], axis=1)
Zm = std(main)
wt = 1.0 / (8.0 + 1.3 * P)
# covariates allowed to shape the noise distribution
Wd = pd.concat([pd.DataFrame({"P": P / 60.0, "sqrtP": np.sqrt(P), "logP": np.log(P), "k": X.PlannedTransferCount.astype(float)}), dm(["ServiceLevel", "DestinationType", "ForecastWeatherSeverity", "CarrierID", "OriginDCID"]),
                X[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm"]].astype(float)], axis=1)
W = std(Wd)
Wsmall = std(Wd[["P", "sqrtP", "logP", "k"] + [c for c in Wd.columns if c.startswith(("ServiceLevel", "DestinationType", "ForecastWeatherSeverity"))] + ["HolidayDemandPeriod"]])
GB_W = ["PlannedTransitHours", "PlannedTransferCount", "ServiceLevel", "DestinationType", "ForecastWeatherSeverity", "CarrierID", "OriginDCID", "HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments",
        "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm"]


def ecdf_sf(z_train, z_new):
    zs = np.sort(z_train)
    return 1.0 - np.searchsorted(zs, z_new, side="right") / (len(zs) + 1.0)


def noise_N0(itr, iva, r, tau):
    vm = Ridge(alpha=10.0).fit(Wsmall[itr], np.log(r ** 2 + 1.0))
    s_tr, s_va = np.exp(0.5 * vm.predict(Wsmall[itr])), np.exp(0.5 * vm.predict(Wsmall[iva]))
    pv = np.empty(iva.sum())
    edges = [0, 30, 54, 84, 1e9]
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        ma, mb = (P[itr] >= lo_) & (P[itr] < hi_), (P[iva] >= lo_) & (P[iva] < hi_)
        pv[mb] = ecdf_sf((r / s_tr)[ma], (tau / s_va)[mb])
    return pv


GRID = np.concatenate([np.arange(-12, 30, 1.0), np.arange(30, 61, 3.0)])


def noise_DR(itr, iva, r, tau, Wm=W, Cinv=1.0):
    """Distribution regression: logit P(residual > s | w) fitted per threshold, interpolated at each row's buffer."""
    L = np.empty((iva.sum(), len(GRID)))
    for j, s in enumerate(GRID):
        lab = (r > s).astype(int)
        if lab.sum() < 30:
            L[:, j] = -12.0
            continue
        m = LogisticRegression(C=Cinv, max_iter=300).fit(Wm[itr], lab)
        L[:, j] = m.decision_function(Wm[iva])
    L = np.minimum.accumulate(L, axis=1)  # survival must not increase with the threshold
    tq = np.clip(tau, GRID[0], GRID[-1])
    j = np.clip(np.searchsorted(GRID, tq, side="right") - 1, 0, len(GRID) - 2)
    f = (tq - GRID[j]) / (GRID[j + 1] - GRID[j])
    rows = np.arange(len(tq))
    logit = L[rows, j] * (1 - f) + L[rows, j + 1] * f
    return 1.0 / (1.0 + np.exp(-logit))


def noise_N3(itr, iva, r, tau, tau_tr, m=6, seed=0):
    """Boosted survival model on augmented thresholds, monotone decreasing in the threshold."""
    rng = np.random.default_rng(seed)
    A = X.loc[itr, GB_W]
    frames, labs = [A.assign(thr=tau_tr)], [(r > tau_tr).astype(int)]
    for _ in range(m):
        s = tau_tr[rng.permutation(len(tau_tr))] + rng.normal(0, 2.0, len(tau_tr))
        frames.append(A.assign(thr=s))
        labs.append((r > s).astype(int))
    D = pd.concat(frames, ignore_index=True)
    mono = [0] * len(GB_W) + [-1]
    mdl = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=16, min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.9, reg_lambda=20.0,
                             monotone_constraints=mono, verbose=-1, n_jobs=12).fit(D, np.concatenate(labs))
    return mdl.predict_proba(X.loc[iva, GB_W].assign(thr=tau))[:, 1]


def noise_N4(itr, iva, ytr, tau, tau_tr):
    """Direct classifier on the predicted buffer plus the noise covariates (binary outcome only)."""
    mono = [0] * len(GB_W) + [-1]
    mdl = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=8, min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=20.0,
                             monotone_constraints=mono, verbose=-1, n_jobs=12).fit(X.loc[itr, GB_W].assign(thr=tau_tr), ytr)
    return mdl.predict_proba(X.loc[iva, GB_W].assign(thr=tau))[:, 1]


res = {}
for scheme, folds in (("wb", list(week_blocks(t))), ("fc", list(forward_chaining(t)))):
    preds = {k: np.full(len(y), np.nan) for k in ["N0", "DR", "DRsmall", "N3", "N4"]}
    for fname, itr, iva in folds:
        m = Ridge(alpha=1.0).fit(Zm[itr], a[itr], sample_weight=wt[itr])
        fit_tr = m.predict(Zm[itr])
        r = a[itr] - fit_tr
        tau_tr = P[itr] - fit_tr
        tau = P[iva] - m.predict(Zm[iva])
        if "N0" in which:
            preds["N0"][iva] = noise_N0(itr, iva, r, tau)
        if "DR" in which:
            preds["DR"][iva] = noise_DR(itr, iva, r, tau)
            preds["DRsmall"][iva] = noise_DR(itr, iva, r, tau, Wm=Wsmall)
        if "N3" in which:
            preds["N3"][iva] = noise_N3(itr, iva, r, tau, tau_tr)
        if "N4" in which:
            preds["N4"][iva] = noise_N4(itr, iva, y[itr], tau, tau_tr)
        print(scheme, fname, "done", flush=True)
    for k, p in preds.items():
        ok = ~np.isnan(p)
        if not ok.any():
            continue
        p = np.clip(p, 1e-4, 1 - 1e-4)
        s, sh = summarize(y[ok], p[ok]), summarize(y[ok & hol], p[ok & hol])
        res[(k, scheme)] = {"auc": s["auc"], "ap": s["ap"], "f1": s["best_f1"], "ll": s["logloss"], "f1@ef1": s["f1_at_ef1_thr"], "mean_p": s["mean_p"], "base": s["base_rate"],
                            "hol_auc": sh["auc"], "hol_ap": sh["ap"], "hol_f1": sh["best_f1"], "hol_ll": sh["logloss"], "hol_f1@ef1": sh["f1_at_ef1_thr"], "hol_mean_p": sh["mean_p"], "hol_base": sh["base_rate"]}
        np.save(OUT + f"noise_{k}_{scheme}.npy", p)
print(pd.DataFrame(res).T.round(4).to_string())
