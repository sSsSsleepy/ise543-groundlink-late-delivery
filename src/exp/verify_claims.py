import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink import prep
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
R = ROOT + "data/raw/"
tr = prep.clean_records(prep.integrate(pd.read_csv(R + "shipment_summary_train.csv"), pd.read_csv(R + "dispatch_conditions_train.csv"))[0])
tr["dow"] = tr.ScheduledDispatchDateTime.dt.day_of_week; tr["weekend"] = (tr.dow >= 5).astype(int)
print("traffic deciles: late, planned hours, share direct, weekend share, holiday share")
b = pd.qcut(tr.RouteTrafficIndex, 10)
print(tr.groupby(b, observed=True).agg(n=("LateDelivery", "size"), late=("LateDelivery", "mean"), plan=("PlannedTransitHours", "mean"), direct=("PlannedTransferCount", lambda s: (s == 0).mean()), weekend=("weekend", "mean"), hol=("HolidayDemandPeriod", "mean"), dist=("DistanceKm", "mean")).round(3).to_string())
print("\ncarrier x DC late rate")
piv = tr.pivot_table(index="CarrierID", columns="OriginDCID", values="LateDelivery", aggfunc="mean"); print(piv.round(2).to_string())
print("best / worst carrier per DC:", {c: (piv[c].idxmin(), piv[c].idxmax()) for c in piv.columns})
print("\nservice x transfers"); print(tr.pivot_table(index="ServiceLevel", columns="PlannedTransferCount", values="LateDelivery", aggfunc="mean").round(3).to_string())
print("\nholiday x severity"); print(tr.pivot_table(index="HolidayDemandPeriod", columns="ForecastWeatherSeverity", values="LateDelivery", aggfunc=["mean", "size"]).round(3).to_string())
num = prep.NUM_SHIP + prep.NUM_COND
c = tr[num].corr(method="spearman")
print("\nspearman: dist-plan %.3f dist-transfers %.3f plan-transfers %.3f | weight-volume %.3f weight-packages %.3f" % (c.loc["DistanceKm", "PlannedTransitHours"], c.loc["DistanceKm", "PlannedTransferCount"], c.loc["PlannedTransitHours", "PlannedTransferCount"], c.loc["ShipmentWeightKg", "ShipmentVolumeM3"], c.loc["ShipmentWeightKg", "PackageCount"]))
print(c.loc[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastTemperatureC"], ["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastTemperatureC", "ForecastPrecipitationMm"]].round(2).to_string())
print("\nmissing vs present late rates and severity mix")
for col in ["ShipmentWeightKg", "ShipmentVolumeM3", "DCUtilizationPct", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]:
    m = tr[col].isna()
    print("  %-30s n=%5d late miss %.3f present %.3f | severe share miss %.3f present %.3f | moderate miss %.3f present %.3f | holiday miss %.3f present %.3f" % (col, m.sum(), tr[m].LateDelivery.mean(), tr[~m].LateDelivery.mean(),
          (tr[m].ForecastWeatherSeverity == "Severe").mean(), (tr[~m].ForecastWeatherSeverity == "Severe").mean(), (tr[m].ForecastWeatherSeverity == "Moderate").mean(), (tr[~m].ForecastWeatherSeverity == "Moderate").mean(), tr[m].HolidayDemandPeriod.mean(), tr[~m].HolidayDemandPeriod.mean()))
print("\nbacklog share ==0: %.3f | <=1: %.3f ; util==100 share %.3f" % ((tr.DCBacklogShipments == 0).mean(), (tr.DCBacklogShipments <= 1).mean(), (tr.DCUtilizationPct >= 99.99).sum() / tr.DCUtilizationPct.notna().sum()))
print("weekday mean volume %.0f weekend %.0f ratio %.2f" % (tr[tr.weekend == 0].groupby("dow").size().mean(), tr[tr.weekend == 1].groupby("dow").size().mean(), tr[tr.weekend == 0].groupby("dow").size().mean() / tr[tr.weekend == 1].groupby("dow").size().mean()))
wk = tr.set_index("ScheduledDispatchDateTime").LateDelivery.resample("W-SUN").agg(["mean", "size"]); wk = wk[wk["size"] >= 100]
out = wk[(wk.index.month < 11)]
print("weekly late rate outside Nov-Dec: min %.3f max %.3f | Nov-Dec max %.3f at %s" % (out["mean"].min(), out["mean"].max(), wk["mean"].max(), wk["mean"].idxmax().date()))
print("carrier share:", (tr.CarrierID.value_counts(normalize=True).sort_index() * 100).round(1).to_dict())
print("planned hours <= 54 share %.3f ; late by plan 12/18/24: %s ; >=102: %.3f" % ((tr.PlannedTransitHours <= 54).mean(), tr[tr.PlannedTransitHours <= 24].groupby("PlannedTransitHours").LateDelivery.mean().round(3).to_dict(), tr[tr.PlannedTransitHours >= 102].LateDelivery.mean()))
print("rural vs urban planned hours:", tr.groupby("DestinationType").PlannedTransitHours.mean().round(1).to_dict(), "distance:", tr.groupby("DestinationType").DistanceKm.mean().round(0).to_dict())
