"""Residual diagnostics of the additive mean model inside the holiday regime (leave-blocks-out predictions)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
C = ROOT + "out/cache/"
X = pd.read_parquet(C + "Xtr.parquet"); meta = pd.read_parquet(C + "meta_tr.parquet")
mu = np.load(ROOT + "out/preds/mu_main_wb.npy")
res = pd.Series(meta.actual_h.to_numpy() - mu)
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
busy = ((meta.ScheduledDispatchDateTime >= "2025-11-01") & (meta.ScheduledDispatchDateTime < "2026-01-01")).to_numpy()
print("mean residual: all %.3f | holiday flag %.3f | Nov-Dec 2025 %.3f | Nov 1-14 2025 %.3f | Nov 1-7 2026 %.3f" % (res.mean(), res[hol].mean(), res[busy].mean(),
      res[((meta.ScheduledDispatchDateTime >= "2025-11-01") & (meta.ScheduledDispatchDateTime < "2025-11-15")).to_numpy()].mean(), res[(meta.ScheduledDispatchDateTime >= "2026-11-01").to_numpy()].mean()))
wk = meta.ScheduledDispatchDateTime.dt.to_period("W").astype(str)
print("weekly mean residual, Oct 2025 - Jan 2026:")
g = res.groupby(wk.to_numpy()).agg(["mean", "size"])
print(g[(g.index >= "2025-10-01") & (g.index < "2026-01-20")].round(3).T.to_string())
print("weekly mean residual, Oct - Nov 2026:")
print(g[(g.index >= "2026-10-01")].round(3).T.to_string())
for c, bins in [("DCBacklogShipments", [-1, 5, 10, 15, 20, 30, 40, 50, 60, 120]), ("DCUtilizationPct", [0, 85, 90, 95, 98, 99.99, 100]), ("CarrierCapacityUtilizationPct", [0, 70, 75, 80, 84, 87, 90, 93, 100]),
                ("RouteTrafficIndex", [0, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 2]), ("ForecastPrecipitationMm", [-1, 0, 3, 8, 13, 20, 60]), ("ForecastTemperatureC", [-20, -5, 0, 5, 10, 15, 50]), ("PlannedTransitHours", [0, 24, 36, 48, 66, 90, 200])]:
    b = pd.cut(X[c], bins)
    a = res[hol].groupby(b[hol].to_numpy(), observed=True).agg(["mean", "size"])
    o = res[~hol].groupby(b[~hol].to_numpy(), observed=True).agg(["mean", "size"])
    print("\n%s  (holiday rows | other rows): mean residual h (n)" % c)
    print(pd.concat([a.add_prefix("hol_"), o.add_prefix("reg_")], axis=1).round(3).to_string())
for c in ["CarrierID", "OriginDCID", "ServiceLevel", "ForecastWeatherSeverity", "DestinationType", "PlannedTransferCount", "DestinationRegion"]:
    a = res[hol].groupby(X[c][hol].to_numpy(), observed=True).agg(["mean", "size"])
    print("\n%s holiday rows:" % c, {k: (round(v["mean"], 2), int(v["size"])) for k, v in a.iterrows()})
