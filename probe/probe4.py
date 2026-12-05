"""Probe 4: value of the recovered planned-hours formula (rounding slack), delivery-time patterns, threshold augmentation."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from common import load, best_f1, CATS

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)

df = load(impute=False)
SM = {"Economy": 1.23, "Standard": 1.0, "Expedited": 0.72}
DA = {"Urban": 0.0, "Suburban": 2.0, "Rural": 6.0}
df["plan_raw"] = (10 + 7 * df.PlannedTransferCount + df.DestinationType.map(DA) + df.DistanceKm / 68.02) * df.ServiceLevel.map(SM)
df["plan_ceil"] = np.ceil(df.plan_raw / 6 - 1e-9) * 6
print("formula reproduces PlannedTransitHours: share %.5f | mismatches %d" % ((df.plan_ceil == df.PlannedTransitHours).mean(), (df.plan_ceil != df.PlannedTransitHours).sum()))
mm = df[df.plan_ceil != df.PlannedTransitHours]
print(mm[["ServiceLevel", "PlannedTransferCount", "DestinationType", "DistanceKm", "plan_raw", "plan_ceil", "PlannedTransitHours"]].head(12).to_string())
df["slack"] = df.PlannedTransitHours - df.plan_raw
print("slack quantiles:", df.slack.quantile([0, .01, .25, .5, .75, .99, 1]).round(3).to_dict())
T = df[df.is_train == 1].copy()
T["D"] = T.actual_h - T.plan_raw
T["e"] = T.actual_h / T.plan_raw
print("late rate by slack bin:", T.groupby(pd.cut(T.slack, [-0.01, 1, 2, 3, 4, 5, 6.01])).LateDelivery.mean().round(4).to_dict())
print("D=actual-plan_raw quantiles:", T.D.quantile([.001, .01, .05, .25, .5, .75, .8, .9, .95, .99, .999]).round(2).to_dict())
print("e=actual/plan_raw by service:", T.groupby("ServiceLevel").e.agg(["mean", "median", "std"]).round(4).to_dict("index"))
print("e by transfers:", T.groupby("PlannedTransferCount").e.agg(["mean", "std"]).round(4).to_dict("index"))
print("e by dest type:", T.groupby("DestinationType").e.agg(["mean", "std"]).round(4).to_dict("index"))
print("corr(D, slack)=%.4f  corr(e, slack)=%.4f" % (T[["D", "slack"]].corr().iloc[0, 1], T[["e", "slack"]].corr().iloc[0, 1]))
print("mean D by slack bin:", T.groupby(pd.cut(T.slack, [-0.01, 1, 2, 3, 4, 5, 6.01])).D.mean().round(3).to_dict())

print("\n=== delivery clock patterns (train)")
a = T.ActualDeliveryDateTime
print("actual delivery hour-of-day hist:", a.dt.hour.value_counts().sort_index().to_dict())
print("actual delivery dow hist:", a.dt.day_of_week.value_counts().sort_index().to_dict())
p = T.PromisedDeliveryDateTime
print("late rate by promised hour-of-day:", T.groupby(p.dt.hour).LateDelivery.mean().round(3).to_dict())
print("late rate by promised dow:", T.groupby(p.dt.day_of_week).LateDelivery.mean().round(3).to_dict())
print("mean e by dispatch dow:", T.groupby("dow").e.mean().round(4).to_dict())
print("mean e by dispatch hour:", T.groupby(T.ScheduledDispatchDateTime.dt.hour).e.mean().round(4).to_dict())
print("actual_h mod 24 hist (3h bins):", (pd.cut(T.actual_h % 24, range(0, 25, 3)).value_counts().sort_index() / len(T)).round(3).to_dict())

print("\n=== chronological folds: effect of formula features and of threshold augmentation")
for c in CATS:
    df[c] = df[c].astype("category")
base = ["OriginDCID", "DestinationRegion", "DestinationType", "RouteID", "CarrierID", "CarrierType", "ServiceLevel", "ProductCategory", "PackageCount", "ShipmentWeightKg", "ShipmentVolumeM3", "DistanceKm",
        "PlannedTransferCount", "PlannedTransitHours", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC",
        "ForecastWeatherSeverity", "HolidayDemandPeriod", "hour", "dow"]
T = df[df.is_train == 1].copy()
T["D"] = T.actual_h - T.plan_raw
folds = {"holiday25": ("2025-11-08", "2026-01-01"), "recent26": ("2026-09-14", "2026-11-08"), "spring26": ("2026-03-01", "2026-04-24"), "summer26": ("2026-06-01", "2026-07-25")}
P = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=16)
res = {}
pooled = {}
for fname, (a_, b_) in folds.items():
    tr = T[T.ScheduledDispatchDateTime < a_]
    va = T[(T.ScheduledDispatchDateTime >= a_) & (T.ScheduledDispatchDateTime < b_)]
    y = va.LateDelivery.values
    out = {}

    def rec(name, p):
        out[name + "_auc"] = roc_auc_score(y, p)
        out[name + "_ap"] = average_precision_score(y, p)
        out[name + "_f1"] = best_f1(y, p)[0]
        pooled.setdefault(name, []).append((y, p))

    m = lgb.LGBMClassifier(**P).fit(tr[base], tr.LateDelivery)
    rec("base", m.predict_proba(va[base])[:, 1])
    f2 = base + ["plan_raw", "slack"]
    m = lgb.LGBMClassifier(**P).fit(tr[f2], tr.LateDelivery)
    rec("+formula", m.predict_proba(va[f2])[:, 1])
    # regression of D without slack/planned, score = predicted D - slack
    f3 = [f for f in base if f != "PlannedTransitHours"] + ["plan_raw"]
    r = lgb.LGBMRegressor(**P).fit(tr[f3], tr.D)
    dhat = r.predict(va[f3])
    rec("regD-slack", dhat - va.slack.values)
    # threshold augmentation: replicate each training row with virtual slack values s; label = D > s
    S = np.array([-3, -1.5, 0, 1, 2, 3, 4, 5, 6, 7.5, 9, 12.0])
    aug = pd.concat([tr[f3].assign(vslack=s, y=(tr.D.values > s).astype(int)) for s in S], ignore_index=True)
    Pa = dict(P, n_estimators=900, min_child_samples=200)
    ma = lgb.LGBMClassifier(**Pa).fit(aug[f3 + ["vslack"]], aug.y)
    rec("aug-thresh", ma.predict_proba(va[f3].assign(vslack=va.slack.values))[:, 1])
    # augmentation restricted to realistic slack range
    S2 = np.arange(0, 6.01, 0.5)
    aug = pd.concat([tr[f3].assign(vslack=s, y=(tr.D.values > s).astype(int)) for s in S2], ignore_index=True)
    ma2 = lgb.LGBMClassifier(**Pa).fit(aug[f3 + ["vslack"]], aug.y)
    rec("aug-0to6", ma2.predict_proba(va[f3].assign(vslack=va.slack.values))[:, 1])
    res[fname] = out
print(pd.DataFrame(res).round(4).to_string())
print("\npooled over folds:")
for name, lst in pooled.items():
    y = np.concatenate([a for a, _ in lst])
    p = np.concatenate([b for _, b in lst])
    print("  %-12s auc %.4f  ap %.4f  bestF1 %.4f" % (name, roc_auc_score(y, p), average_precision_score(y, p), best_f1(y, p)[0]))
