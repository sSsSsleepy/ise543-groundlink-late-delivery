"""Candidate designs for the delay-hours model, calibration check, and blends with the classifiers."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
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
wt = 1.0 / (39.6 + (0.096 * P) ** 2)


def dm(cols, drop_first=True):
    return pd.get_dummies(X[cols], dtype=float, drop_first=drop_first)


def h(s, k):
    return np.maximum(s - k, 0.0)


def std(Z):
    Z = Z.astype(float)
    return ((Z - Z.mean()) / Z.std().replace(0, 1)).to_numpy()


svc = dm(["ServiceLevel"])
k = X.PlannedTransferCount.astype(float)
cap, tr, util, bl, pr, tmp = X.CarrierCapacityUtilizationPct, X.RouteTrafficIndex, X.DCUtilizationPct, X.DCBacklogShipments, X.ForecastPrecipitationMm, X.ForecastTemperatureC
main = pd.concat([svc, svc.mul(X.DistanceKm, axis=0).add_suffix("_x_dist"), svc.mul(k, axis=0).add_suffix("_x_k"),
                  X[["DistanceKm", "PlannedTransferCount"]].astype(float), pd.get_dummies(X.ServiceLevel.astype(str) + "_" + X.DestinationType.astype(str), dtype=float, drop_first=True),
                  pd.Series(P, name="P"), dm(["CarrierID"]), dm(["RouteID"]), dm(["ForecastWeatherSeverity"]),
                  X[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]].astype(float),
                  pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True)], axis=1)
cap_h = pd.DataFrame({"c80": h(cap, 80), "c85": h(cap, 85), "c90": h(cap, 90)})
cond = pd.DataFrame({"backlog": bl, "util": util, "cap": cap, "traffic": tr})
PxC = cond.mul(P / 24.0, axis=0).add_prefix("P_")
kxC = cond.mul(k, axis=0).add_prefix("k_")
more_h = pd.DataFrame({"u90": h(util, 90), "u97": h(util, 97), "u100": (util >= 99.99).astype(float), "b10": h(bl, 10), "b30": h(bl, 30), "t10": h(tr, 1.0), "t11": h(tr, 1.1), "t12": h(tr, 1.2),
                       "p5": h(pr, 5), "p12": h(pr, 12), "p20": h(pr, 20), "cold5": h(-tmp, -5), "cold0": h(-tmp, 0), "hot28": h(tmp, 28)})
designs = {
    "D0 main": [main],
    "D1 +cap hinges": [main, cap_h],
    "D2 +cap hinges +PxCond": [main, cap_h, PxC],
    "D3 +cap hinges +kxCond": [main, cap_h, kxC],
    "D4 +cap hinges +PxCond +other hinges": [main, cap_h, PxC, more_h],
    "D5 +cap hinges +other hinges": [main, cap_h, more_h],
}
Wd = pd.concat([pd.DataFrame({"P": P / 60.0, "sqrtP": np.sqrt(P), "logP": np.log(P), "k": k}), dm(["ServiceLevel", "DestinationType", "ForecastWeatherSeverity"]), X.HolidayDemandPeriod.astype(float)], axis=1)
Ws = std(Wd)
EDGES = [0, 30, 54, 84, 1e9]


def ecdf_sf(z_train, z_new):
    zs = np.sort(z_train)
    return 1.0 - np.searchsorted(zs, z_new, side="right") / (len(zs) + 1.0)


def fit_predict(Z, itr, iva, alpha=1.0):
    m = Ridge(alpha=alpha).fit(Z[itr], a[itr], sample_weight=wt[itr])
    r = a[itr] - m.predict(Z[itr])
    mu = m.predict(Z[iva])
    vm = Ridge(alpha=10.0).fit(Ws[itr], np.log(r ** 2 + 1.0))
    s_tr, s_va = np.exp(0.5 * vm.predict(Ws[itr])), np.exp(0.5 * vm.predict(Ws[iva]))
    tau = P[iva] - mu
    pv = np.empty(iva.sum())
    for lo_, hi_ in zip(EDGES[:-1], EDGES[1:]):
        ma, mb = (P[itr] >= lo_) & (P[itr] < hi_), (P[iva] >= lo_) & (P[iva] < hi_)
        pv[mb] = ecdf_sf((r / s_tr)[ma], (tau / s_va)[mb])
    return np.clip(pv, 1e-4, 1 - 1e-4), mu


def row(name, scheme, p, ok=None):
    ok = ~np.isnan(p) if ok is None else ok
    s, sh = summarize(y[ok], p[ok]), summarize(y[ok & hol], p[ok & hol])
    return {"model": name, "scheme": scheme, "auc": s["auc"], "ap": s["ap"], "f1": s["best_f1"], "ll": s["logloss"], "f1@ef1": s["f1_at_ef1_thr"], "mean_p": s["mean_p"], "base": s["base_rate"],
            "hol_auc": sh["auc"], "hol_ap": sh["ap"], "hol_f1": sh["best_f1"], "hol_ll": sh["logloss"], "hol_f1@ef1": sh["f1_at_ef1_thr"], "hol_mean_p": sh["mean_p"], "hol_base": sh["base_rate"]}


rows = []
oof = {}
for dname, parts in designs.items():
    Z = np.hstack([std(p_) for p_ in parts])
    for scheme, folds in SCHEMES.items():
        p = np.full(len(y), np.nan)
        for _, itr, iva in folds:
            p[iva], _ = fit_predict(Z, itr, iva)
        oof[(dname, scheme)] = p
        rows.append(row(dname, scheme, p))
    print(pd.DataFrame(rows[-2:]).round(4).to_string(header=len(rows) == 2, index=False), flush=True)

best = "D2 +cap hinges +PxCond"
print("\n=== calibration of %s (leave-blocks-out predictions)" % best)
p = oof[(best, "wb")]
dec = pd.qcut(p, 10, duplicates="drop")
print(pd.DataFrame({"pred": pd.Series(p).groupby(dec, observed=True).mean(), "actual": pd.Series(y).groupby(dec, observed=True).mean(), "n": pd.Series(y).groupby(dec, observed=True).size()}).round(4).to_string())
for lo_, hi_ in zip(EDGES[:-1], EDGES[1:]):
    m_ = (P >= lo_) & (P < hi_)
    print("  planned hours [%g, %g): mean pred %.4f actual %.4f n=%d" % (lo_, hi_, p[m_].mean(), y[m_].mean(), m_.sum()))
# isotonic calibration, itself cross-validated across the time blocks
cal = np.full(len(y), np.nan)
for _, itr, iva in SCHEMES["wb"]:
    cal[iva] = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p[itr], y[itr]).predict(p[iva])
rows.append(row(best + " + isotonic", "wb", cal))
print(pd.DataFrame(rows[-1:]).round(4).to_string(index=False))

print("\n=== blends with the classifiers (logit average), leave-blocks-out and forward-chaining")
def logit(q):
    q = np.clip(q, 1e-5, 1 - 1e-5)
    return np.log(q / (1 - q))


zoo = {n: np.load(OUT + n + ".npz") for n in ["lgb", "lgb_linear", "logreg_raw", "xgb_d3", "lgb_small"] if os.path.exists(OUT + n + ".npz")}
for scheme in ("wb", "fc"):
    d = oof[(best, scheme)]
    ok = ~np.isnan(d)
    for combo, wts in [(["lgb"], [0.3]), (["lgb_linear"], [0.3]), (["logreg_raw"], [0.3]), (["logreg_raw"], [0.5]), (["lgb", "logreg_raw"], [0.2, 0.2]), (["lgb_linear", "logreg_raw"], [0.2, 0.2]), (["xgb_d3", "lgb_linear", "logreg_raw"], [0.15, 0.15, 0.2])]:
        if not all(c in zoo for c in combo):
            continue
        z = (1 - sum(wts)) * logit(d)
        for c, w in zip(combo, wts):
            z = z + w * logit(zoo[c][scheme])
        rows.append(row("blend %.1f dist + %s" % (1 - sum(wts), "+".join("%.2f %s" % (w, c) for c, w in zip(combo, wts))), scheme, 1 / (1 + np.exp(-z)), ok))
    for c in zoo:
        rows.append(row("zoo " + c, scheme, zoo[c][scheme], ok))
res = pd.DataFrame(rows)
print(res[res.model.str.startswith(("blend", "zoo", "D2"))].sort_values(["scheme", "hol_ll"]).round(4).to_string(index=False))
res.to_csv(ROOT + "out/dist6.csv", index=False)
for (dname, scheme), p in oof.items():
    np.save(OUT + "dist6_%s_%s.npy" % (dname.split()[0], scheme), p)
