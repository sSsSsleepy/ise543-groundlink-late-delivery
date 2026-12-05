"""Probe 1: structural checks of the GroundLink data (run on the Workbench VM)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))).replace("\\", "/").rstrip("/") + "/"
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)

D = ROOT + "data/raw/"
st = pd.read_csv(D + "shipment_summary_train.csv")
dt = pd.read_csv(D + "dispatch_conditions_train.csv")
sp = pd.read_csv(D + "shipment_summary_predict.csv")
dp = pd.read_csv(D + "dispatch_conditions_predict.csv")
tr = st.merge(dt, on="ShipmentID", validate="one_to_one")
te = sp.merge(dp, on="ShipmentID", validate="one_to_one")
tr["is_train"] = 1
te["is_train"] = 0
df = pd.concat([tr, te], ignore_index=True)
for c in ["ScheduledDispatchDateTime", "PromisedDeliveryDateTime", "ActualDeliveryDateTime"]:
    df[c] = pd.to_datetime(df[c], utc=True, format="mixed")
for c in ["DestinationType", "ProductCategory", "OriginDCID", "DestinationRegion", "RouteID", "CarrierID", "CarrierType", "ServiceLevel", "ForecastWeatherSeverity"]:
    df[c + "_raw"] = df[c]
    df[c] = df[c].str.strip().str.title() if c in ("DestinationType", "ProductCategory") else df[c].str.strip()

df["date"] = df.ScheduledDispatchDateTime.dt.floor("D")
df["hour"] = df.ScheduledDispatchDateTime.dt.hour + df.ScheduledDispatchDateTime.dt.minute / 60
df["dow"] = df.ScheduledDispatchDateTime.dt.dayofweek
df["plan_from_ts"] = (df.PromisedDeliveryDateTime - df.ScheduledDispatchDateTime).dt.total_seconds() / 3600
df["actual_h"] = (df.ActualDeliveryDateTime - df.ScheduledDispatchDateTime).dt.total_seconds() / 3600
df["delay_h"] = (df.ActualDeliveryDateTime - df.PromisedDeliveryDateTime).dt.total_seconds() / 3600
df["ratio"] = df.actual_h / df.PlannedTransitHours
T = df[df.is_train == 1]

print("=== 1. timestamp consistency")
print("promised == dispatch + planned:", (np.isclose(df.plan_from_ts, df.PlannedTransitHours)).mean(), "| max abs diff", (df.plan_from_ts - df.PlannedTransitHours).abs().max())
print("late == (actual > promised):", ((T.delay_h > 0).astype(int) == T.LateDelivery).mean(), "| n mismatches", ((T.delay_h > 0).astype(int) != T.LateDelivery).sum())
print("actual_h quantiles:", T.actual_h.quantile([0, .001, .01, .1, .5, .9, .99, .999, 1]).round(3).to_dict())
print("ratio quantiles:", T.ratio.quantile([0, .001, .01, .1, .25, .5, .75, .8, .85, .9, .95, .99, .999, 1]).round(3).to_dict())
print("delay_h quantiles:", T.delay_h.quantile([0, .01, .1, .5, .8, .9, .95, .99, 1]).round(2).to_dict())
print("delay exactly 0:", (T.delay_h == 0).sum(), "| actual_h*1000 integer share:", np.isclose((T.actual_h * 1000) % 1, 0, atol=1e-4).mean() + np.isclose((T.actual_h * 1000) % 1, 1, atol=1e-4).mean())
print("PlannedTransitHours values:", sorted(df.PlannedTransitHours.unique()))
print("dispatch minute values:", sorted(df.ScheduledDispatchDateTime.dt.minute.unique()), "| second values:", sorted(df.ScheduledDispatchDateTime.dt.second.unique()))
print("dispatch hour hist (train):", T.ScheduledDispatchDateTime.dt.hour.value_counts().sort_index().to_dict())
print("dow counts (train):", T.dow.value_counts().sort_index().to_dict())
print("late by hour:", T.groupby(T.ScheduledDispatchDateTime.dt.hour).LateDelivery.mean().round(3).to_dict())
print("late by dow:", T.groupby("dow").LateDelivery.mean().round(3).to_dict())
print("ratio by dow:", T.groupby("dow").ratio.mean().round(4).to_dict())

print("\n=== 2. planned transit structure")
df["kmh_plan"] = df.DistanceKm / df.PlannedTransitHours
print(df.groupby("ServiceLevel").agg(n=("ShipmentID", "size"), dist=("DistanceKm", "mean"), plan=("PlannedTransitHours", "mean"), kmh=("kmh_plan", "mean"), kmh_min=("kmh_plan", "min"), kmh_max=("kmh_plan", "max")).round(2))
print(df.groupby(["ServiceLevel", "PlannedTransferCount"]).agg(n=("ShipmentID", "size"), dist=("DistanceKm", "mean"), plan=("PlannedTransitHours", "mean"), kmh=("kmh_plan", "mean"), kmh_sd=("kmh_plan", "std")).round(2))
print("transfers vs distance:", df.groupby("PlannedTransferCount").DistanceKm.agg(["min", "mean", "max", "size"]).round(0).to_dict("index"))
print("route distance spread (first 12 routes):")
print(df.groupby("RouteID").DistanceKm.agg(["min", "median", "max", "std", "size"]).round(1).head(12))
print("route -> n DC, n region, n carriers:", df.groupby("RouteID").agg(dc=("OriginDCID", "nunique"), reg=("DestinationRegion", "nunique"), car=("CarrierID", "nunique")).describe().loc[["min", "max"]].to_dict())
print("carrier -> type nunique:", df.groupby("CarrierID").CarrierType.nunique().max(), df.groupby("CarrierID").CarrierType.first().to_dict())
print("carrier x DC counts:")
print(pd.crosstab(df.CarrierID, df.OriginDCID))
print("carrier x region counts:")
print(pd.crosstab(df.CarrierID, df.DestinationRegion))
print("carrier x service counts:")
print(pd.crosstab(df.CarrierID, df.ServiceLevel))

print("\n=== 3. grain of dispatch-condition columns (max nunique within group, train+pred)")
conds = ["DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC", "ForecastWeatherSeverity", "HolidayDemandPeriod"]
grains = {"date": ["date"], "date+DC": ["date", "OriginDCID"], "date+carrier": ["date", "CarrierID"], "date+route": ["date", "RouteID"], "date+region": ["date", "DestinationRegion"],
          "date+DC+carrier": ["date", "OriginDCID", "CarrierID"], "date+route+carrier": ["date", "RouteID", "CarrierID"]}
res = {}
for gname, g in grains.items():
    gb = df.groupby(g)
    res[gname] = {c: "%d/%.3f" % (gb[c].nunique().max(), (gb[c].nunique() > 1).mean()) for c in conds}
print(pd.DataFrame(res).T)

print("\n=== 4. missingness")
miss_cols = ["ShipmentWeightKg", "ShipmentVolumeM3"] + conds[:6]
print("late rate when missing vs not:")
for c in miss_cols:
    print("  %-30s miss=%.4f (n=%d)  present=%.4f" % (c, T[T[c].isna()].LateDelivery.mean(), T[c].isna().sum(), T[T[c].notna()].LateDelivery.mean()))
print("rows with k missing:", df[miss_cols].isna().sum(axis=1).value_counts().sort_index().to_dict())
print("missing share by month (DCUtilizationPct):", df.groupby(df.date.dt.strftime("%Y-%m")).DCUtilizationPct.apply(lambda s: s.isna().mean()).round(3).to_dict())
dirty = (df.DestinationType_raw != df.DestinationType) | (df.ProductCategory_raw != df.ProductCategory)
print("dirty-category rows: %d; late rate dirty=%.4f clean=%.4f" % (dirty.sum(), T[dirty[T.index]].LateDelivery.mean(), T[~dirty[T.index]].LateDelivery.mean()))
for c in ["OriginDCID", "DestinationRegion", "RouteID", "CarrierID", "CarrierType", "ServiceLevel", "ForecastWeatherSeverity"]:
    print(" ", c, "raw nunique:", df[c + "_raw"].nunique(), "clean:", df[c].nunique())

print("\n=== 5. weight / volume anomalies")
df["w_per_pkg"] = df.ShipmentWeightKg / df.PackageCount
df["v_per_pkg"] = df.ShipmentVolumeM3 / df.PackageCount
df["density"] = df.ShipmentWeightKg / df.ShipmentVolumeM3
for c in ["ShipmentWeightKg", "ShipmentVolumeM3", "w_per_pkg", "v_per_pkg", "density", "PackageCount"]:
    print("  %-18s" % c, df[c].quantile([0, .001, .01, .25, .5, .75, .99, .995, .999, .9999, 1]).round(4).tolist())
print("by product: median w/pkg, v/pkg, density")
print(df.groupby("ProductCategory").agg(w=("w_per_pkg", "median"), v=("v_per_pkg", "median"), dens=("density", "median"), w99=("w_per_pkg", lambda s: s.quantile(.99)), wmax=("w_per_pkg", "max"), vmax=("v_per_pkg", "max")).round(3))
print("top 15 weights:")
print(df.nlargest(15, "ShipmentWeightKg")[["ShipmentID", "ProductCategory", "PackageCount", "ShipmentWeightKg", "ShipmentVolumeM3", "density", "is_train", "LateDelivery"]])
print("top 10 volumes:")
print(df.nlargest(10, "ShipmentVolumeM3")[["ShipmentID", "ProductCategory", "PackageCount", "ShipmentWeightKg", "ShipmentVolumeM3", "density", "is_train", "LateDelivery"]])
print("PackageCount hist:", df.PackageCount.value_counts().sort_index().to_dict())

print("\n=== 6. other numeric anomalies")
for c in ["DistanceKm", "PlannedTransferCount", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]:
    print("  %-30s" % c, df[c].quantile([0, .001, .01, .25, .5, .75, .99, .999, 1]).round(3).tolist())
print("severity vs precip:")
print(df.groupby("ForecastWeatherSeverity").ForecastPrecipitationMm.describe().round(2))
print("holiday period dates (train):", T[T.HolidayDemandPeriod == 1].date.min(), T[T.HolidayDemandPeriod == 1].date.max(), "| distinct ranges:")
hd = df.groupby("date").HolidayDemandPeriod.mean()
chg = hd[(hd.round() != hd.round().shift())]
print(chg)
print("days with mixed holiday flag:", ((hd > 0) & (hd < 1)).sum())

print("\n=== 7. late rate / mean ratio by category (train)")
for c in ["ServiceLevel", "CarrierType", "CarrierID", "OriginDCID", "DestinationRegion", "DestinationType", "ProductCategory", "ForecastWeatherSeverity", "HolidayDemandPeriod", "PlannedTransferCount", "PackageCount"]:
    print(T.groupby(c).agg(n=("LateDelivery", "size"), late=("LateDelivery", "mean"), ratio=("ratio", "mean"), ratio_sd=("ratio", "std"), actual=("actual_h", "mean"), plan=("PlannedTransitHours", "mean")).round(4))
print("late by planned hours:")
print(T.groupby("PlannedTransitHours").agg(n=("LateDelivery", "size"), late=("LateDelivery", "mean"), ratio=("ratio", "mean"), ratio_sd=("ratio", "std")).round(4))

print("\n=== 8. binned numeric vs late / ratio (train)")
for c in ["DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC", "DistanceKm", "ShipmentWeightKg", "ShipmentVolumeM3", "kmh_plan", "hour"]:
    src = df.loc[T.index, c] if c in ("kmh_plan",) else T[c]
    try:
        b = pd.qcut(src, 12, duplicates="drop")
    except Exception as e:  # noqa
        print(c, "qcut failed", e)
        continue
    print(T.groupby(b, observed=True).agg(n=("LateDelivery", "size"), late=("LateDelivery", "mean"), ratio=("ratio", "mean")).round(4))

print("\n=== 9. monthly conditions train vs predict")
print(df.groupby(df.date.dt.strftime("%Y-%m")).agg(n=("ShipmentID", "size"), late=("LateDelivery", "mean"), ratio=("ratio", "mean"), util=("DCUtilizationPct", "mean"), backlog=("DCBacklogShipments", "mean"), cap=("CarrierCapacityUtilizationPct", "mean"),
                                                   traffic=("RouteTrafficIndex", "mean"), precip=("ForecastPrecipitationMm", "mean"), temp=("ForecastTemperatureC", "mean"), hol=("HolidayDemandPeriod", "mean")).round(3))
