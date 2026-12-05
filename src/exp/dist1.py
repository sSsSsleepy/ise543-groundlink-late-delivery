"""Distributional-regression probe: model actual transit hours (mean + scale + residual shape), derive P(late).

Compares parametric designs for the mean:  additive hours / proportional to planned hours / both.
"""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import forward_chaining, summarize, week_blocks  # noqa: E402

C = ROOT + "out/cache/"
Xtr = pd.read_parquet(C + "Xtr.parquet")
meta = pd.read_parquet(C + "meta_tr.parquet")
y = meta.LateDelivery.to_numpy()
a = meta.actual_h.to_numpy()
P = meta.PlannedTransitHours.to_numpy(dtype=float)
t = meta.ScheduledDispatchDateTime
hol = (meta.HolidayDemandPeriod == 1).to_numpy()


def hinge(s, k):
    return np.maximum(s - k, 0.0)


def design(X):
    cats = ["OriginDCID", "DestinationRegion", "DestinationType", "RouteID", "CarrierID", "ServiceLevel", "ProductCategory", "ForecastWeatherSeverity"]
    D = pd.get_dummies(X[cats], dtype=float)
    N = pd.DataFrame(index=X.index)
    for c in ["PackageCount", "log_weight", "log_volume", "DistanceKm", "PlannedTransferCount", "plan_raw_hours", "round_slack_hours", "DCUtilizationPct", "DCBacklogShipments",
              "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC", "HolidayDemandPeriod", "dispatch_hour"]:
        N[c] = X[c].astype(float)
    for k in range(1, 5):
        N[f"k{k}"] = (X.PlannedTransferCount == k).astype(float)
    for dday in range(1, 7):
        N[f"dow{dday}"] = (X.dispatch_dow == dday).astype(float)
    N["util_h90"] = hinge(X.DCUtilizationPct, 90)
    N["util_h97"] = hinge(X.DCUtilizationPct, 97)
    N["util_100"] = (X.DCUtilizationPct >= 99.99).astype(float)
    N["backlog_h10"] = hinge(X.DCBacklogShipments, 10)
    N["backlog_h30"] = hinge(X.DCBacklogShipments, 30)
    N["backlog_log"] = np.log1p(X.DCBacklogShipments)
    N["cap_h80"] = hinge(X.CarrierCapacityUtilizationPct, 80)
    N["cap_h88"] = hinge(X.CarrierCapacityUtilizationPct, 88)
    N["traffic_h1"] = hinge(X.RouteTrafficIndex, 1.0)
    N["traffic_h11"] = hinge(X.RouteTrafficIndex, 1.1)
    N["traffic_h12"] = hinge(X.RouteTrafficIndex, 1.2)
    N["precip_h5"] = hinge(X.ForecastPrecipitationMm, 5)
    N["precip_h12"] = hinge(X.ForecastPrecipitationMm, 12)
    N["precip_h20"] = hinge(X.ForecastPrecipitationMm, 20)
    N["cold_5"] = hinge(-X.ForecastTemperatureC, -5)
    N["cold_0"] = hinge(-X.ForecastTemperatureC, 0)
    N["hot_28"] = hinge(X.ForecastTemperatureC, 28)
    N["freezing_precip"] = X.freezing_precip.astype(float)
    return pd.concat([D, N], axis=1)


B0 = design(Xtr)
mu_, sd_ = B0.mean(), B0.std().replace(0, 1)
Bz = ((B0 - mu_) / sd_).to_numpy()
Pn = (P / 60.0)[:, None]
designs = {
    "additive": np.hstack([Bz, Pn]),
    "proportional": np.hstack([Bz * Pn, Pn]),
    "both": np.hstack([Bz, Bz * Pn, Pn]),
}
# variance design: a few drivers of spread
V = pd.DataFrame({"P": P, "sqrtP": np.sqrt(P), "k": Xtr.PlannedTransferCount.astype(float), "hol": Xtr.HolidayDemandPeriod.astype(float), "sev": Xtr.sev_rank.astype(float)})
V = pd.concat([V, pd.get_dummies(Xtr[["ServiceLevel", "CarrierID", "DestinationType"]], dtype=float)], axis=1).to_numpy()
V = (V - V.mean(0)) / V.std(0)


def ecdf_sf(z_train, z_new):
    zs = np.sort(z_train)
    return 1.0 - np.searchsorted(zs, z_new, side="right") / (len(zs) + 1.0)


def run(dname, alpha=3.0, weighted=False, strata=False):
    Z = designs[dname]
    out = {}
    for scheme, splitter in (("fc", forward_chaining(t)), ("wb", week_blocks(t))):
        p = np.full(len(y), np.nan)
        mu = np.full(len(y), np.nan)
        for _, itr, iva in splitter:
            w = 1.0 / (20 + P[itr]) if weighted else None
            m = Ridge(alpha=alpha).fit(Z[itr], a[itr], sample_weight=w)
            r = a[itr] - m.predict(Z[itr])
            mu[iva] = m.predict(Z[iva])
            vm = Ridge(alpha=10.0).fit(V[itr], np.log(r ** 2 + 1.0))
            s_tr = np.exp(0.5 * vm.predict(V[itr]))
            s_va = np.exp(0.5 * vm.predict(V[iva]))
            z_tr = r / s_tr
            z_va = (P[iva] - mu[iva]) / s_va
            if strata:
                pv = np.empty(iva.sum())
                edges = [0, 30, 54, 84, 1e9]
                for lo_, hi_ in zip(edges[:-1], edges[1:]):
                    ma, mb = (P[itr] >= lo_) & (P[itr] < hi_), (P[iva] >= lo_) & (P[iva] < hi_)
                    pv[mb] = ecdf_sf(z_tr[ma], z_va[mb])
                p[iva] = pv
            else:
                p[iva] = ecdf_sf(z_tr, z_va)
        ok = ~np.isnan(p)
        s = summarize(y[ok], np.clip(p[ok], 1e-4, 1 - 1e-4))
        sh = summarize(y[ok & hol], np.clip(p[ok & hol], 1e-4, 1 - 1e-4))
        r2 = 1 - ((a[ok] - mu[ok]) ** 2).sum() / ((a[ok] - a[ok].mean()) ** 2).sum()
        out.update({f"{scheme}_r2": r2, f"{scheme}_auc": s["auc"], f"{scheme}_ap": s["ap"], f"{scheme}_f1": s["best_f1"], f"{scheme}_ll": s["logloss"], f"{scheme}_hol_auc": sh["auc"], f"{scheme}_hol_f1": sh["best_f1"]})
        np.save(ROOT + f"out/preds/dist_{dname}_{int(weighted)}{int(strata)}_{scheme}.npy", p)
    return out


rows = []
for dname in ["additive", "proportional", "both"]:
    for weighted, strata in [(False, False), (True, True)]:
        r = run(dname, weighted=weighted, strata=strata)
        r.update(design=dname, weighted=weighted, strata=strata, n_cols=designs[dname].shape[1])
        rows.append(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
print(pd.DataFrame(rows).set_index(["design", "weighted", "strata"]).round(4).to_string())
