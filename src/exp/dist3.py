"""Refine the additive mean model of actual hours: weighting, extra terms, drift / recency."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import forward_chaining, summarize, week_blocks  # noqa: E402

pd.set_option("display.width", 250)
C = ROOT + "out/cache/"
X = pd.read_parquet(C + "Xtr.parquet")
meta = pd.read_parquet(C + "meta_tr.parquet")
a = meta.actual_h.to_numpy()
y = meta.LateDelivery.to_numpy()
P = meta.PlannedTransitHours.to_numpy(dtype=float)
t = meta.ScheduledDispatchDateTime
days = (t - t.min()).dt.total_seconds().to_numpy() / 86400.0
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
WB = list(week_blocks(t))
FC = list(forward_chaining(t))


def dm(cols, drop_first=True):
    return pd.get_dummies(X[cols], dtype=float, drop_first=drop_first)


svc = dm(["ServiceLevel"])
struct = pd.concat([svc, svc.mul(X.DistanceKm, axis=0).add_suffix("_x_dist"), svc.mul(X.PlannedTransferCount, axis=0).add_suffix("_x_k"),
                    X[["DistanceKm", "PlannedTransferCount"]].astype(float), pd.get_dummies(X.ServiceLevel.astype(str) + "_" + X.DestinationType.astype(str), dtype=float, drop_first=True),
                    pd.Series(P, name="P")], axis=1)
main = pd.concat([struct, dm(["CarrierID"]), dm(["RouteID"]), dm(["ForecastWeatherSeverity"]),
                  X[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]].astype(float),
                  pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True)], axis=1)
extra = {
    "product+hour+weight": pd.concat([dm(["ProductCategory"]), X[["dispatch_hour", "log_weight", "log_volume", "PackageCount"]].astype(float)], axis=1),
    "DC+region dummies": dm(["OriginDCID", "DestinationRegion"]),
    "cap^2 + traffic^2": pd.concat([((X.CarrierCapacityUtilizationPct - 75) ** 2).rename("cap2"), ((X.RouteTrafficIndex - 1.04) ** 2).rename("tr2")], axis=1),
    "k dummies": pd.get_dummies(X.PlannedTransferCount.astype(int), prefix="k", dtype=float, drop_first=True),
    "plan_raw + slack": X[["plan_raw_hours"]].astype(float),
    "weather ends (precip_o, precip_d, sev_o, sev_d, temp_o)": X[["precip_o", "precip_d", "sev_o", "sev_d", "temp_o"]].astype(float),
    "lags DC (util/backlog)": X[[c for c in X.columns if c.startswith(("util_", "backlog_")) and c not in ("backlog_vs_net",)]].astype(float),
    "lags carrier cap": X[[c for c in X.columns if c.startswith("cap_") and c != "cap_vs_net"]].astype(float),
    "lags traffic": X[[c for c in X.columns if c.startswith("traffic_") and c != "traffic_vs_net"]].astype(float),
    "lags weather": X[[c for c in X.columns if c.startswith(("precip_l", "precip_d1", "precip_m", "precip_v", "sev_l", "sev_d1", "sev_m", "sev_v"))]].astype(float),
    "network": X[[c for c in X.columns if c.startswith("net_") or c.endswith("_vs_net")]].astype(float),
    "counts": X[["n_day", "n_dc_day", "n_car_day", "n_route_day", "n_dc_car_day", "rank_in_dc_day"]].astype(float),
    "calendar": X[["month", "day_of_year", "days_to_dec25", "day_of_month"]].astype(float),
    "promised dow/hour": pd.concat([pd.get_dummies(X.promised_dow.astype(int), prefix="pdow", dtype=float, drop_first=True), X[["promised_hour"]].astype(float)], axis=1),
    "missing flags": X[["flags_missing"]].astype(float),
}


def std(Z):
    Z = Z.astype(float)
    Z = Z.fillna(Z.median())
    return ((Z - Z.mean()) / Z.std().replace(0, 1)).to_numpy()


def cv(Z, folds, alpha=1.0, w=None):
    pred = np.full(len(a), np.nan)
    for _, itr, iva in folds:
        pred[iva] = Ridge(alpha=alpha).fit(Z[itr], a[itr], sample_weight=None if w is None else w[itr]).predict(Z[iva])
    ok = ~np.isnan(pred)
    return 1 - ((a[ok] - pred[ok]) ** 2).sum() / ((a[ok] - a[ok].mean()) ** 2).sum(), pred


def wr2(pred, w):
    ok = ~np.isnan(pred)
    return 1 - (w[ok] * (a[ok] - pred[ok]) ** 2).sum() / (w[ok] * (a[ok] - np.average(a[ok], weights=w[ok])) ** 2).sum()


Zm = std(main)
wt = 1.0 / (8.0 + 1.3 * P)
print("=== mean model: CV R2 (wb / fc), unweighted R2 and precision-weighted R2")
r_wb, p_wb = cv(Zm, WB)
r_fc, p_fc = cv(Zm, FC)
print("  main effects, OLS                     wb %.5f  fc %.5f | weighted wb %.5f fc %.5f" % (r_wb, r_fc, wr2(p_wb, wt), wr2(p_fc, wt)))
r_wbw, p_wbw = cv(Zm, WB, w=wt)
r_fcw, p_fcw = cv(Zm, FC, w=wt)
print("  main effects, WLS (1/var)             wb %.5f  fc %.5f | weighted wb %.5f fc %.5f" % (r_wbw, r_fcw, wr2(p_wbw, wt), wr2(p_fcw, wt)))
for alpha in (0.01, 10.0, 100.0, 1000.0):
    print("  WLS ridge alpha=%-7g              wb %.5f  fc %.5f | weighted wb %.5f fc %.5f" % (alpha, cv(Zm, WB, alpha, wt)[0], cv(Zm, FC, alpha, wt)[0], wr2(cv(Zm, WB, alpha, wt)[1], wt), wr2(cv(Zm, FC, alpha, wt)[1], wt)))

print("\n=== extra term families on top of the main effects (WLS): gain in precision-weighted CV R2")
b_wb, b_fc = wr2(p_wbw, wt), wr2(p_fcw, wt)
rows = []
for name, Ze in extra.items():
    Z = np.hstack([Zm, std(Ze)])
    rows.append((name, Ze.shape[1], wr2(cv(Z, WB, 1.0, wt)[1], wt) - b_wb, wr2(cv(Z, FC, 1.0, wt)[1], wt) - b_fc))
print(pd.DataFrame(rows, columns=["family", "cols", "gain_wb", "gain_fc"]).round(5).to_string(index=False))

print("\n=== drift: recency-weighted fits evaluated forward in time (fc folds from 2026 on), precision-weighted R2")
fc26 = [f for f in FC if f[0] != "hol25"]
for hl in (None, 720, 360, 180, 90):
    pred = np.full(len(a), np.nan)
    for _, itr, iva in fc26:
        w = wt[itr] if hl is None else wt[itr] * 0.5 ** ((days[itr].max() - days[itr]) / hl)
        pred[iva] = Ridge(alpha=1.0).fit(Zm[itr], a[itr], sample_weight=w).predict(Zm[iva])
    print("  half-life %-5s  weighted R2 %.5f  | mean residual by fold: %s" % (hl, wr2(pred, wt), [round(float(np.mean((a - pred)[iva])), 2) for _, _, iva in fc26]))
tr_terms = {
    "linear time trend": pd.DataFrame({"t": days}),
    "year-2026 shift": pd.DataFrame({"y26": (t >= "2026-01-01").astype(float).to_numpy()}),
    "carrier x time": dm(["CarrierID"], drop_first=False).mul(days / 365.0, axis=0),
    "DC x time": dm(["OriginDCID"], drop_first=False).mul(days / 365.0, axis=0),
    "route x time": dm(["RouteID"], drop_first=False).mul(days / 365.0, axis=0),
}
for name, Ze in tr_terms.items():
    Z = np.hstack([Zm, std(Ze)])
    pred = np.full(len(a), np.nan)
    for _, itr, iva in fc26:
        pred[iva] = Ridge(alpha=1.0).fit(Z[itr], a[itr], sample_weight=wt[itr]).predict(Z[iva])
    print("  + %-18s weighted R2 %.5f" % (name, wr2(pred, wt)))

print("\n=== forward bias check: mean residual (hours) of the fc predictions by fold, and by carrier / DC for the last two folds")
res = a - p_fcw
for name, _, iva in FC:
    print("  %-6s n=%5d mean resid %+.3f  late rate %.3f" % (name, iva.sum(), res[iva].mean(), y[iva].mean()))
last = FC[-1][2] | FC[-2][2]
print("  by carrier:", pd.Series(res[last]).groupby(X.CarrierID[last].to_numpy()).mean().round(2).to_dict())
print("  by DC:", pd.Series(res[last]).groupby(X.OriginDCID[last].to_numpy()).mean().round(2).to_dict())
np.save(ROOT + "out/preds/mu_main_wb.npy", p_wbw)
np.save(ROOT + "out/preds/mu_main_fc.npy", p_fcw)
