"""Congestion-regime terms for the additive hours model, judged on the holiday rows (the prediction window is all holiday regime)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import summarize, week_blocks  # noqa: E402

pd.set_option("display.width", 250)
C = ROOT + "out/cache/"
X = pd.read_parquet(C + "Xtr.parquet")
meta = pd.read_parquet(C + "meta_tr.parquet")
a = meta.actual_h.to_numpy()
y = meta.LateDelivery.to_numpy()
P = meta.PlannedTransitHours.to_numpy(dtype=float)
t = meta.ScheduledDispatchDateTime
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
busy = hol | ((t >= "2025-11-01") & (t < "2025-11-15")).to_numpy() | (t >= "2026-11-01").to_numpy()
WB = list(week_blocks(t))
wt = 1.0 / (39.6 + (0.096 * P) ** 2)


def dm(cols, drop_first=True):
    return pd.get_dummies(X[cols], dtype=float, drop_first=drop_first)


def h(s, k):
    return np.maximum(s - k, 0.0)


def std(Z):
    Z = Z.astype(float)
    return ((Z - Z.mean()) / Z.std().replace(0, 1)).to_numpy()


svc = dm(["ServiceLevel"])
main = pd.concat([svc, svc.mul(X.DistanceKm, axis=0).add_suffix("_x_dist"), svc.mul(X.PlannedTransferCount, axis=0).add_suffix("_x_k"),
                  X[["DistanceKm", "PlannedTransferCount"]].astype(float), pd.get_dummies(X.ServiceLevel.astype(str) + "_" + X.DestinationType.astype(str), dtype=float, drop_first=True),
                  pd.Series(P, name="P"), dm(["CarrierID"]), dm(["RouteID"]), dm(["ForecastWeatherSeverity"]),
                  X[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]].astype(float),
                  pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True)], axis=1)
H = X.HolidayDemandPeriod.astype(float)
k = X.PlannedTransferCount.astype(float)
cap, tr, util, bl, pr, tmp = X.CarrierCapacityUtilizationPct, X.RouteTrafficIndex, X.DCUtilizationPct, X.DCBacklogShipments, X.ForecastPrecipitationMm, X.ForecastTemperatureC
ctype = dm(["CarrierType"])
cond = pd.DataFrame({"backlog": bl, "util": util, "cap": cap, "traffic": tr})
fam = {
    "cap hinges 80/85/90": pd.DataFrame({"c80": h(cap, 80), "c85": h(cap, 85), "c90": h(cap, 90)}),
    "cap hinge 82": pd.DataFrame({"c82": h(cap, 82)}),
    "traffic hinges 1.1/1.2": pd.DataFrame({"t11": h(tr, 1.1), "t12": h(tr, 1.2)}),
    "traffic hinge 1.2": pd.DataFrame({"t12": h(tr, 1.2)}),
    "util: ==100 flag, low hinge": pd.DataFrame({"u100": (util >= 99.99).astype(float), "ulow": h(-util, -85)}),
    "backlog hinges 20/40": pd.DataFrame({"b20": h(bl, 20), "b40": h(bl, 40)}),
    "precip hinges 8/20": pd.DataFrame({"p8": h(pr, 8), "p20": h(pr, 20)}),
    "k x conditions": cond.mul(k, axis=0).add_prefix("k_"),
    "P x conditions": cond.mul(P / 24.0, axis=0).add_prefix("P_"),
    "k x holiday": pd.DataFrame({"kH": k * H}),
    "P x holiday": pd.DataFrame({"PH": P / 24.0 * H}),
    "holiday x carrier": dm(["CarrierID"]).mul(H, axis=0),
    "holiday x carrier type": ctype.mul(H, axis=0),
    "holiday x DC": dm(["OriginDCID"]).mul(H, axis=0),
    "holiday x service/dest": dm(["ServiceLevel", "DestinationType"]).mul(H, axis=0),
    "holiday x severity/precip": pd.concat([dm(["ForecastWeatherSeverity"]).mul(H, axis=0), (pr * H).rename("prH")], axis=1),
    "holiday x conditions": cond.mul(H, axis=0).add_prefix("H_"),
    "carrier type x cap": ctype.mul(cap, axis=0),
    "cold x precip": pd.DataFrame({"cp5": pr * (tmp < 5), "cp0": pr * (tmp < 0)}),
    "month-of-season (Nov/Dec flags)": pd.DataFrame({"nov": (t.dt.month == 11).astype(float).to_numpy(), "dec": (t.dt.month == 12).astype(float).to_numpy()}),
}
Wd = pd.concat([pd.DataFrame({"P": P / 60.0, "sqrtP": np.sqrt(P), "logP": np.log(P), "k": k}), dm(["ServiceLevel", "DestinationType", "ForecastWeatherSeverity"]), H.rename("H")], axis=1)
Ws = std(Wd)


def ecdf_sf(z_train, z_new):
    zs = np.sort(z_train)
    return 1.0 - np.searchsorted(zs, z_new, side="right") / (len(zs) + 1.0)


def evaluate(Z, alpha=1.0):
    mu = np.full(len(a), np.nan)
    p = np.full(len(a), np.nan)
    for _, itr, iva in WB:
        m = Ridge(alpha=alpha).fit(Z[itr], a[itr], sample_weight=wt[itr])
        r = a[itr] - m.predict(Z[itr])
        mu[iva] = m.predict(Z[iva])
        vm = Ridge(alpha=10.0).fit(Ws[itr], np.log(r ** 2 + 1.0))
        s_tr, s_va = np.exp(0.5 * vm.predict(Ws[itr])), np.exp(0.5 * vm.predict(Ws[iva]))
        tau = P[iva] - mu[iva]
        pv = np.empty(iva.sum())
        edges = [0, 30, 54, 84, 1e9]
        for lo_, hi_ in zip(edges[:-1], edges[1:]):
            ma, mb = (P[itr] >= lo_) & (P[itr] < hi_), (P[iva] >= lo_) & (P[iva] < hi_)
            pv[mb] = ecdf_sf((r / s_tr)[ma], (tau / s_va)[mb])
        p[iva] = pv
    p = np.clip(p, 1e-4, 1 - 1e-4)
    e2 = wt * (a - mu) ** 2
    s_all, s_h, s_b = summarize(y, p), summarize(y[hol], p[hol]), summarize(y[busy], p[busy])
    return {"wmse_all": e2.mean() / wt.mean(), "wmse_hol": e2[hol].mean() / wt[hol].mean(), "auc": s_all["auc"], "ll": s_all["logloss"], "f1": s_all["best_f1"],
            "hol_auc": s_h["auc"], "hol_ll": s_h["logloss"], "hol_f1": s_h["best_f1"], "hol_ap": s_h["ap"], "busy_auc": s_b["auc"], "busy_ll": s_b["logloss"], "busy_f1": s_b["best_f1"]}, mu, p


base_fams = [f for f in sys.argv[1:] if f in fam]
print("base families:", base_fams)
Zm = np.hstack([std(main)] + [std(fam[f]) for f in base_fams])
base, mu0, p0 = evaluate(Zm)
print("baseline:", {k_: round(v, 5) for k_, v in base.items()})
rows = []
for name, Ze in fam.items():
    if name in base_fams:
        continue
    r, _, _ = evaluate(np.hstack([Zm, std(Ze)]))
    rows.append({"family": name, "cols": Ze.shape[1], **{k_: r[k_] - base[k_] for k_ in base}})
    print(name, {k_: round(v, 5) for k_, v in rows[-1].items() if k_ not in ("family",)}, flush=True)
tab = pd.DataFrame(rows).set_index("family")
print("\nchange vs baseline (negative wmse / ll is better; positive auc / f1 is better):")
print(tab.round(5).to_string())
tab.to_csv(ROOT + "out/dist5_%d.csv" % len(base_fams))
