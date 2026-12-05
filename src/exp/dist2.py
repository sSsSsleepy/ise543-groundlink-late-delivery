"""Dissect the additive hours model: coefficients, remaining structure in residuals, residual distribution."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import week_blocks  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
C = ROOT + "out/cache/"
X = pd.read_parquet(C + "Xtr.parquet")
meta = pd.read_parquet(C + "meta_tr.parquet")
a = meta.actual_h.to_numpy()
P = meta.PlannedTransitHours.to_numpy(dtype=float)
t = meta.ScheduledDispatchDateTime
folds = list(week_blocks(t))


def cv_r2(Z, target=a, alpha=1e-3):
    pred = np.full(len(target), np.nan)
    for _, itr, iva in folds:
        pred[iva] = Ridge(alpha=alpha).fit(Z[itr], target[itr]).predict(Z[iva])
    return 1 - ((target - pred) ** 2).sum() / ((target - target.mean()) ** 2).sum(), pred


def dummies(cols):
    return pd.get_dummies(X[cols], dtype=float, drop_first=True)


print("=== 1. minimal structural models (CV R2 on actual hours, leave-time-blocks-out)")
base_num = pd.DataFrame({"P": P, "plan_raw": X.plan_raw_hours, "dist": X.DistanceKm, "k": X.PlannedTransferCount.astype(float)})
blocks = {
    "P only": base_num[["P"]],
    "plan_raw only": base_num[["plan_raw"]],
    "P + plan_raw": base_num[["P", "plan_raw"]],
    "dist + k + service + dest": pd.concat([base_num[["dist", "k"]], dummies(["ServiceLevel", "DestinationType"])], axis=1),
    "dist*service + k*service + dest*service": pd.concat([dummies(["ServiceLevel"]).mul(1, axis=0)] + [dummies(["ServiceLevel"]).mul(base_num[c], axis=0).add_suffix("_x_" + c) for c in ["dist", "k"]] + [base_num[["dist", "k"]], pd.get_dummies(X.ServiceLevel.astype(str) + "_" + X.DestinationType.astype(str), dtype=float, drop_first=True)], axis=1),
}
for name, Z in blocks.items():
    print("  %-45s R2 %.5f" % (name, cv_r2(Z.to_numpy(dtype=float))[0]))
struct = blocks["dist*service + k*service + dest*service"]
print("  %-45s R2 %.5f" % ("structure + P", cv_r2(pd.concat([struct, base_num[["P"]]], axis=1).to_numpy(dtype=float))[0]))
print("  %-45s R2 %.5f" % ("structure + P + plan_raw", cv_r2(pd.concat([struct, base_num[["P", "plan_raw"]]], axis=1).to_numpy(dtype=float))[0]))

print("\n=== 2. add delay drivers one family at a time on top of [P + structure]")
core = pd.concat([struct, base_num[["P"]]], axis=1)
fam = {
    "carrier": dummies(["CarrierID"]), "DC": dummies(["OriginDCID"]), "region": dummies(["DestinationRegion"]), "route": dummies(["RouteID"]), "product": dummies(["ProductCategory"]),
    "severity": dummies(["ForecastWeatherSeverity"]), "holiday": X[["HolidayDemandPeriod"]], "util": X[["DCUtilizationPct"]], "backlog": X[["DCBacklogShipments"]],
    "cap": X[["CarrierCapacityUtilizationPct"]], "traffic": X[["RouteTrafficIndex"]], "precip": X[["ForecastPrecipitationMm"]], "temp": X[["ForecastTemperatureC"]],
    "dow": pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True), "hour": X[["dispatch_hour"]], "weight": X[["log_weight", "log_volume", "PackageCount"]],
}
r0 = cv_r2(core.to_numpy(dtype=float))[0]
print("  core R2 %.5f" % r0)
for name, Zf in fam.items():
    r = cv_r2(pd.concat([core, Zf], axis=1).to_numpy(dtype=float))[0]
    print("  + %-10s R2 %.5f  (gain %.5f)" % (name, r, r - r0))
allf = pd.concat([core] + list(fam.values()), axis=1)
r_all, pred_all = cv_r2(allf.to_numpy(dtype=float))
print("  all main effects (linear numerics)           R2 %.5f" % r_all)

print("\n=== 3. shape of each numeric driver: replace the linear term by a 12-bin step function")
for c in ["DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC", "dispatch_hour", "DistanceKm", "log_weight", "PackageCount"]:
    b = pd.get_dummies(pd.qcut(X[c], 12, duplicates="drop"), dtype=float, drop_first=True)
    r = cv_r2(pd.concat([allf, b], axis=1).to_numpy(dtype=float))[0]
    # partial effect by bin: mean residual of the all-linear model within bins
    res = a - pred_all
    prof = pd.Series(res).groupby(pd.qcut(X[c], 12, duplicates="drop"), observed=True).mean().round(2)
    print("  %-30s R2 %.5f (gain %.5f) | residual profile by bin: %s" % (c, r, r - r_all, prof.to_list()))

print("\n=== 4. interactions: gain in CV R2 when adding one interaction block to the all-main-effects model")
ia = {
    "carrier x service": pd.get_dummies(X.CarrierID.astype(str) + "|" + X.ServiceLevel.astype(str), dtype=float, drop_first=True),
    "carrier x DC": pd.get_dummies(X.CarrierID.astype(str) + "|" + X.OriginDCID.astype(str), dtype=float, drop_first=True),
    "carrier x region": pd.get_dummies(X.CarrierID.astype(str) + "|" + X.DestinationRegion.astype(str), dtype=float, drop_first=True),
    "carrier x desttype": pd.get_dummies(X.CarrierID.astype(str) + "|" + X.DestinationType.astype(str), dtype=float, drop_first=True),
    "carrier x holiday": dummies(["CarrierID"]).mul(X.HolidayDemandPeriod, axis=0),
    "carrier x severity": pd.get_dummies(X.CarrierID.astype(str) + "|" + X.ForecastWeatherSeverity.astype(str), dtype=float, drop_first=True),
    "carrier x cap": dummies(["CarrierID"]).mul(X.CarrierCapacityUtilizationPct, axis=0),
    "carrier x dist": dummies(["CarrierID"]).mul(X.DistanceKm / 1000, axis=0),
    "carrier x k": dummies(["CarrierID"]).mul(X.PlannedTransferCount, axis=0),
    "carrier x traffic": dummies(["CarrierID"]).mul(X.RouteTrafficIndex, axis=0),
    "DC x backlog": dummies(["OriginDCID"]).mul(X.DCBacklogShipments, axis=0),
    "DC x util": dummies(["OriginDCID"]).mul(X.DCUtilizationPct, axis=0),
    "DC x holiday": dummies(["OriginDCID"]).mul(X.HolidayDemandPeriod, axis=0),
    "service x backlog/util/cap": pd.concat([dummies(["ServiceLevel"]).mul(X[c], axis=0).add_suffix(c) for c in ["DCBacklogShipments", "DCUtilizationPct", "CarrierCapacityUtilizationPct"]], axis=1),
    "service x severity": pd.get_dummies(X.ServiceLevel.astype(str) + "|" + X.ForecastWeatherSeverity.astype(str), dtype=float, drop_first=True),
    "service x holiday": dummies(["ServiceLevel"]).mul(X.HolidayDemandPeriod, axis=0),
    "dist x traffic": (X.DistanceKm / 1000 * X.RouteTrafficIndex).to_frame("i"),
    "P x traffic": (P / 24 * X.RouteTrafficIndex).to_frame("i"),
    "dist x severity": dummies(["ForecastWeatherSeverity"]).mul(X.DistanceKm / 1000, axis=0),
    "dist x precip": (X.DistanceKm / 1000 * X.ForecastPrecipitationMm).to_frame("i"),
    "k x util/backlog": pd.concat([(X.PlannedTransferCount * X.DCUtilizationPct).rename("i1"), (X.PlannedTransferCount * X.DCBacklogShipments).rename("i2")], axis=1),
    "k x holiday": (X.PlannedTransferCount * X.HolidayDemandPeriod).to_frame("i"),
    "k x severity": dummies(["ForecastWeatherSeverity"]).mul(X.PlannedTransferCount, axis=0),
    "k x cap": (X.PlannedTransferCount * X.CarrierCapacityUtilizationPct).to_frame("i"),
    "desttype x severity": pd.get_dummies(X.DestinationType.astype(str) + "|" + X.ForecastWeatherSeverity.astype(str), dtype=float, drop_first=True),
    "desttype x traffic": dummies(["DestinationType"]).mul(X.RouteTrafficIndex, axis=0),
    "desttype x holiday": dummies(["DestinationType"]).mul(X.HolidayDemandPeriod, axis=0),
    "product x temp": dummies(["ProductCategory"]).mul(X.ForecastTemperatureC, axis=0),
    "product x service": pd.get_dummies(X.ProductCategory.astype(str) + "|" + X.ServiceLevel.astype(str), dtype=float, drop_first=True),
    "temp x precip (freezing)": X[["freezing_precip"]],
    "util x backlog": (X.DCUtilizationPct * X.DCBacklogShipments / 100).to_frame("i"),
    "holiday x backlog/util/cap/traffic": pd.concat([(X.HolidayDemandPeriod * X[c]).rename(c) for c in ["DCBacklogShipments", "DCUtilizationPct", "CarrierCapacityUtilizationPct", "RouteTrafficIndex"]], axis=1),
    "severity x temp": dummies(["ForecastWeatherSeverity"]).mul(X.ForecastTemperatureC, axis=0),
    "dow x traffic": pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True).mul(X.RouteTrafficIndex, axis=0),
}
res_rows = []
for name, Zi in ia.items():
    Zi = Zi.astype(float)
    Zi = (Zi - Zi.mean()) / Zi.std().replace(0, 1)
    r = cv_r2(np.hstack([allf.to_numpy(dtype=float), Zi.to_numpy()]), alpha=1.0)[0]
    res_rows.append((name, Zi.shape[1], r - r_all))
print(pd.DataFrame(res_rows, columns=["interaction", "cols", "R2_gain"]).sort_values("R2_gain", ascending=False).round(5).to_string(index=False))

print("\n=== 5. what a boosted model still finds in the residual of the all-main-effects model")
res = a - pred_all
feats = [c for c in X.columns if c not in ("plan_kmh",)]
pred_r = np.zeros(len(a))
for _, itr, iva in folds:
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=20, verbose=-1, n_jobs=8).fit(X.loc[itr, feats], res[itr])
    pred_r[iva] = m.predict(X.loc[iva, feats])
print("  CV R2 of linear + boosted residual: %.5f (gain %.5f)" % (1 - ((a - pred_all - pred_r) ** 2).sum() / ((a - a.mean()) ** 2).sum(), 1 - ((a - pred_all - pred_r) ** 2).sum() / ((a - a.mean()) ** 2).sum() - r_all))
m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=200, verbose=-1, n_jobs=8).fit(X[feats], res)
imp = pd.Series(m.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
print("  top gain features in residual model:", (imp / imp.sum()).round(3).head(18).to_dict())

print("\n=== 6. residual distribution of the all-main-effects model")
z = pd.Series(res)
print("  sd %.3f skew %.3f kurt %.3f" % (z.std(), z.skew(), z.kurt()))
for name, key in [("planned hours", pd.cut(P, [0, 24, 36, 48, 66, 90, 200])), ("transfers", X.PlannedTransferCount), ("service", X.ServiceLevel), ("severity", X.ForecastWeatherSeverity), ("holiday", X.HolidayDemandPeriod),
                  ("carrier", X.CarrierID), ("desttype", X.DestinationType), ("DC", X.OriginDCID)]:
    g = z.groupby(np.asarray(key) if not hasattr(key, "values") else key.values, observed=True)
    print("  by %-14s" % name, pd.DataFrame({"n": g.size(), "sd": g.std(), "skew": g.skew(), "q05": g.quantile(.05), "q50": g.median(), "q95": g.quantile(.95)}).round(2).to_dict("index"))
mfull = LinearRegression().fit(allf.to_numpy(dtype=float), a)
coef = pd.Series(mfull.coef_, index=allf.columns)
print("\n=== 7. full-data coefficients (hours)")
print(coef.round(4).to_string())
print("intercept", round(float(mfull.intercept_), 4))
