"""Probe 2: how planned hours are built, what drives actual hours, and whether hidden time-varying effects exist."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from common import load, best_f1, CATS

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)

df = load()
print("remaining NaN after group imputation:", df[["DCUtilizationPct", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]].isna().sum().to_dict())
T = df[df.is_train == 1].copy()

print("\n=== A. is PlannedTransitHours a deterministic step function of distance within (service, transfers)?")
rows = []
for (s, k), g in df.groupby(["ServiceLevel", "PlannedTransferCount"]):
    r = g.groupby("PlannedTransitHours").DistanceKm.agg(["min", "max", "size"])
    overlap = (r["min"].shift(-1) < r["max"]).sum()
    rows.append((s, k, len(g), len(r), overlap))
print(pd.DataFrame(rows, columns=["service", "transfers", "n", "n_plan_values", "overlapping_bins"]).to_string())
g = df[(df.ServiceLevel == "Standard") & (df.PlannedTransferCount == 1)]
print(g.groupby("PlannedTransitHours").DistanceKm.agg(["min", "max", "size"]).round(1))
# more factors? check within (service, transfers, carrier type, destination type)
for extra in [["CarrierType"], ["DestinationType"], ["CarrierID"], ["CarrierID", "DestinationType"], ["CarrierID", "DestinationType", "OriginDCID"], ["RouteID", "CarrierID", "DestinationType"]]:
    tot_overlap = 0
    tot_bins = 0
    for _, g in df.groupby(["ServiceLevel", "PlannedTransferCount"] + extra):
        r = g.groupby("PlannedTransitHours").DistanceKm.agg(["min", "max"])
        tot_overlap += (r["min"].shift(-1) < r["max"]).sum()
        tot_bins += len(r)
    print("  + %-40s overlapping bins %d / %d" % (extra, tot_overlap, tot_bins))
# transfers deterministic from distance?
r = df.groupby("PlannedTransferCount").DistanceKm.agg(["min", "max"])
print("transfers by distance range:\n", r)
for extra in [["RouteID"], ["CarrierID"], ["ServiceLevel"], ["DestinationType"], ["CarrierType", "ServiceLevel"]]:
    tot_overlap = 0
    tot = 0
    for _, g in df.groupby(extra):
        r = g.groupby("PlannedTransferCount").DistanceKm.agg(["min", "max"])
        tot_overlap += (r["min"].shift(-1) < r["max"]).sum()
        tot += len(r)
    print("  transfers | %-30s overlapping %d / %d" % (extra, tot_overlap, tot))

print("\n=== B. linear fit of planned hours: plan ~ a + b*dist + c*transfers by service (to see the generating formula)")
for s, g in df.groupby("ServiceLevel"):
    X = np.column_stack([np.ones(len(g)), g.DistanceKm, g.PlannedTransferCount])
    beta, *_ = np.linalg.lstsq(X, g.PlannedTransitHours, rcond=None)
    res = g.PlannedTransitHours - X @ beta
    print("  %-10s a=%.2f b=%.5f (=> %.1f km/h) c=%.2f | resid sd %.2f min %.2f max %.2f" % (s, beta[0], beta[1], 1 / beta[1], beta[2], res.std(), res.min(), res.max()))

print("\n=== C. actual hours: linear decomposition (train)")
for s, g in T.groupby("ServiceLevel"):
    X = np.column_stack([np.ones(len(g)), g.DistanceKm, g.PlannedTransferCount])
    beta, *_ = np.linalg.lstsq(X, g.actual_h, rcond=None)
    res = g.actual_h - X @ beta
    print("  %-10s a=%.2f b=%.5f (=> %.1f km/h) c=%.2f | resid sd %.2f" % (s, beta[0], beta[1], 1 / beta[1], beta[2], res.std()))
print("actual_h per km by carrier (median of actual_h/dist*1000):", (T.actual_h / T.DistanceKm * 1000).groupby(T.CarrierID).median().round(2).to_dict())

print("\n=== D. LightGBM regression / classification with a chronological split")
for c in CATS:
    df[c] = df[c].astype("category")
df["kmh_plan"] = df.DistanceKm / df.PlannedTransitHours
df["month"] = df.ScheduledDispatchDateTime.dt.month
df["doy"] = df.ScheduledDispatchDateTime.dt.dayofyear
base = ["OriginDCID", "DestinationRegion", "DestinationType", "RouteID", "CarrierID", "CarrierType", "ServiceLevel", "ProductCategory", "PackageCount", "ShipmentWeightKg", "ShipmentVolumeM3", "DistanceKm",
        "PlannedTransferCount", "PlannedTransitHours", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC",
        "ForecastWeatherSeverity", "HolidayDemandPeriod", "hour", "dow"]
T = df[df.is_train == 1].copy()
folds = {"holiday25": ("2025-11-08", "2026-01-01"), "recent26": ("2026-09-14", "2026-11-08"), "spring26": ("2026-03-01", "2026-04-24")}
P = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=16)
oof = {}
for fname, (a, b) in folds.items():
    tr = T[T.ScheduledDispatchDateTime < a]
    va = T[(T.ScheduledDispatchDateTime >= a) & (T.ScheduledDispatchDateTime < b)]
    out = {"n_tr": len(tr), "n_va": len(va), "late_va": va.LateDelivery.mean()}
    # 1) plain classifier on raw features
    m = lgb.LGBMClassifier(**P).fit(tr[base], tr.LateDelivery)
    p = m.predict_proba(va[base])[:, 1]
    out["clf_auc"], out["clf_ap"] = roc_auc_score(va.LateDelivery, p), average_precision_score(va.LateDelivery, p)
    out["clf_f1"], _, out["clf_k"] = best_f1(va.LateDelivery, p)
    # 2) + kmh_plan
    m = lgb.LGBMClassifier(**P).fit(tr[base + ["kmh_plan"]], tr.LateDelivery)
    p2 = m.predict_proba(va[base + ["kmh_plan"]])[:, 1]
    out["clf+kmh_auc"] = roc_auc_score(va.LateDelivery, p2)
    out["clf+kmh_f1"] = best_f1(va.LateDelivery, p2)[0]
    # 3) regression on actual hours (without planned) -> score = predicted_actual / planned
    feats_np = [f for f in base if f != "PlannedTransitHours"]
    r = lgb.LGBMRegressor(**P).fit(tr[feats_np], tr.actual_h)
    pa = r.predict(va[feats_np])
    sc = pa / va.PlannedTransitHours
    out["reg_actual_r2"] = 1 - ((va.actual_h - pa) ** 2).sum() / ((va.actual_h - va.actual_h.mean()) ** 2).sum()
    out["reg_actual_auc"] = roc_auc_score(va.LateDelivery, sc)
    out["reg_actual_f1"] = best_f1(va.LateDelivery, sc.values)[0]
    # 4) regression on log ratio with planned
    r2 = lgb.LGBMRegressor(**P).fit(tr[base + ["kmh_plan"]], np.log(tr.ratio))
    pr = r2.predict(va[base + ["kmh_plan"]])
    out["reg_logratio_auc"] = roc_auc_score(va.LateDelivery, pr)
    out["reg_logratio_f1"] = best_f1(va.LateDelivery, pr)[0]
    # 5) regression on delay hours
    r3 = lgb.LGBMRegressor(**P).fit(tr[base + ["kmh_plan"]], tr.delay_h)
    pd_ = r3.predict(va[base + ["kmh_plan"]])
    out["reg_delay_auc"] = roc_auc_score(va.LateDelivery, pd_)
    out["reg_delay_f1"] = best_f1(va.LateDelivery, pd_)[0]
    oof[fname] = out
    if fname == "holiday25":
        imp = pd.Series(m.booster_.feature_importance("gain"), index=base + ["kmh_plan"]).sort_values(ascending=False)
        print("gain importance (clf+kmh):", (imp / imp.sum()).round(3).head(15).to_dict())
        T.loc[va.index, "p_clf"] = p2
        T.loc[va.index, "pa"] = pa
print(pd.DataFrame(oof).round(4))

print("\n=== E. residual structure of actual hours (in-sample-free: 5 chronological blocks, fit on the other blocks)")
T = T.sort_values("ScheduledDispatchDateTime")
T["blk"] = (np.arange(len(T)) * 5 // len(T))
T["pa_cv"] = np.nan
feats_np = [f for f in base if f != "PlannedTransitHours"]
for b in range(5):
    r = lgb.LGBMRegressor(**P).fit(T.loc[T.blk != b, feats_np], T.loc[T.blk != b, "actual_h"])
    T.loc[T.blk == b, "pa_cv"] = r.predict(T.loc[T.blk == b, feats_np])
T["res"] = T.actual_h - T.pa_cv
T["res_rel"] = T.res / T.pa_cv
print("overall R2 %.4f | resid sd %.3f | rel resid sd %.4f" % (1 - T.res.var() / T.actual_h.var(), T.res.std(), T.res_rel.std()))
print("resid sd by predicted-actual decile (abs / rel):")
dec = pd.qcut(T.pa_cv, 10)
print(T.groupby(dec, observed=True).agg(n=("res", "size"), sd=("res", "std"), rel_sd=("res_rel", "std"), skew=("res", "skew"), mean=("res", "mean")).round(3))
print("resid quantiles:", T.res.quantile([.001, .01, .05, .25, .5, .75, .95, .99, .999]).round(2).to_dict())
print("rel resid quantiles:", T.res_rel.quantile([.001, .01, .05, .25, .5, .75, .95, .99, .999]).round(3).to_dict())
print("resid sd by transfers:", T.groupby("PlannedTransferCount").res.std().round(2).to_dict())
print("resid sd by service:", T.groupby("ServiceLevel", observed=True).res.std().round(2).to_dict())
print("resid sd by carrier:", T.groupby("CarrierID", observed=True).res.std().round(2).to_dict())
print("resid sd by severity:", T.groupby("ForecastWeatherSeverity", observed=True).res.std().round(2).to_dict())
print("resid sd by holiday:", T.groupby("HolidayDemandPeriod").res.std().round(2).to_dict())
print("resid sd by desttype:", T.groupby("DestinationType", observed=True).res.std().round(2).to_dict())

print("\n=== F. hidden group-time effects: variance of group-mean residuals vs. what independence implies")
T["week"] = T.ScheduledDispatchDateTime.dt.to_period("W").astype(str)
sd0 = T.res.std()
for name, keys in {"date": ["date"], "date+DC": ["date", "OriginDCID"], "date+carrier": ["date", "CarrierID"], "date+route": ["date", "RouteID"], "date+region": ["date", "DestinationRegion"], "date+DC+carrier": ["date", "OriginDCID", "CarrierID"],
                   "week+carrier": ["week", "CarrierID"], "week+DC": ["week", "OriginDCID"], "week+route": ["week", "RouteID"], "week": ["week"]}.items():
    g = T.groupby(keys, observed=True).res.agg(["mean", "size", "std"])
    g = g[g["size"] >= 5]
    # standardised group means: under independence z ~ N(0,1) (approximately)
    z = g["mean"] / (g["std"].fillna(sd0).clip(lower=1e-6) / np.sqrt(g["size"]))
    z0 = g["mean"] / (sd0 / np.sqrt(g["size"]))
    print("  %-18s groups=%6d  var(z, pooled sd)=%.3f  var(z, own sd)=%.3f  mean|grp mean|=%.3f" % (name, len(g), z0.var(), z.var(), g["mean"].abs().mean()))
# autocorrelation of daily DC / carrier mean residual
for key in ["OriginDCID", "CarrierID", "RouteID", "DestinationRegion"]:
    piv = T.groupby(["date", key], observed=True).res.mean().unstack()
    ac = {lag: np.nanmean([piv[c].autocorr(lag) for c in piv.columns]) for lag in (1, 2, 3, 7, 14, 28)}
    print("  autocorr of daily mean resid by %-18s" % key, {k: round(v, 3) for k, v in ac.items()})
piv = T.groupby("date").res.mean()
print("  autocorr of daily mean resid overall", {lag: round(piv.autocorr(lag), 3) for lag in (1, 2, 3, 7, 14, 28)})
# same for late-indicator residual on the holiday fold
h = T[T.p_clf.notna()].copy()
h["r"] = h.LateDelivery - h.p_clf
for key in ["OriginDCID", "CarrierID"]:
    piv = h.groupby(["date", key], observed=True).r.mean().unstack()
    print("  holiday fold clf resid autocorr by", key, {lag: round(np.nanmean([piv[c].autocorr(lag) for c in piv.columns]), 3) for lag in (1, 2, 3, 7)})
print("  holiday fold: weekly late rate actual vs predicted")
print(h.groupby(h.ScheduledDispatchDateTime.dt.to_period("W").astype(str)).agg(n=("r", "size"), late=("LateDelivery", "mean"), pred=("p_clf", "mean")).round(3))
print("  holiday fold: by carrier actual vs predicted")
print(h.groupby("CarrierID", observed=True).agg(n=("r", "size"), late=("LateDelivery", "mean"), pred=("p_clf", "mean")).round(3))
