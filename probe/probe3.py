"""Probe 3: recover the planned-hours formula, study missing-snapshot structure, long-run drift."""
import numpy as np
import pandas as pd
from common import load

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)

df = load(impute=False)
T = df[df.is_train == 1]

print("=== 1. planned-hours formula: distance thresholds between consecutive planned values")
rows = []
for (s, k, d), g in df.groupby(["ServiceLevel", "PlannedTransferCount", "DestinationType"]):
    r = g.groupby("PlannedTransitHours").DistanceKm.agg(["min", "max", "size"])
    hs = r.index.values
    for i in range(len(hs) - 1):
        if hs[i + 1] - hs[i] == 6:
            lo, hi = r["max"].iloc[i], r["min"].iloc[i + 1]
            rows.append((s, k, d, hs[i], lo, hi, (lo + hi) / 2, hi - lo, r["size"].iloc[i], r["size"].iloc[i + 1]))
B = pd.DataFrame(rows, columns=["service", "k", "dest", "h", "lo", "hi", "b", "gap", "n_lo", "n_hi"])
print("n boundaries:", len(B), "| gap quantiles:", B.gap.quantile([0, .25, .5, .75, .9, 1]).round(2).to_dict())
print(B[(B.service == "Standard") & (B.dest == "Urban")].round(1).to_string())
for s, g in B.groupby("service"):
    g = g[g.gap < 15]
    X = pd.get_dummies(g[["k", "dest"]].astype(str), drop_first=False).astype(float)
    X = X.drop(columns=["dest_Urban"])  # k dummies carry the intercepts
    X["b"] = g.b
    beta, *_ = np.linalg.lstsq(X.values, g.h.values, rcond=None)
    res = g.h.values - X.values @ beta
    print("\n  %s: resid sd %.3f max|res| %.3f | km per hour = %.2f" % (s, res.std(), np.abs(res).max(), 1 / beta[-1]))
    print("   ", dict(zip(X.columns, np.round(beta, 3))))
# is distance slope identical across k / dest? fit separately per (service,k,dest)
print("\n per-cell slope (hours per 1000 km) and intercept:")
cells = []
for (s, k, d), g in B.groupby(["service", "k", "dest"]):
    g = g[g.gap < 15]
    if len(g) >= 3:
        sl, ic = np.polyfit(g.b, g.h, 1)
        cells.append((s, k, d, len(g), sl * 1000, ic, (g.h - (sl * g.b + ic)).abs().max()))
print(pd.DataFrame(cells, columns=["service", "k", "dest", "n", "h_per_1000km", "intercept", "max_abs_res"]).round(3).to_string())

print("\n=== 2. missing snapshot structure")
for c, keys in {"DCUtilizationPct": ["date", "OriginDCID"], "CarrierCapacityUtilizationPct": ["date", "CarrierID"], "RouteTrafficIndex": ["date", "RouteID"], "ForecastPrecipitationMm": ["date", "RouteID"],
                "ForecastTemperatureC": ["date", "DestinationRegion"]}.items():
    g = df.groupby(keys)[c].agg(lambda s: s.isna().mean())
    print("  %-30s groups=%d  all-missing=%d  partially-missing=%d" % (c, len(g), (g == 1).sum(), ((g > 0) & (g < 1)).sum()))
print("weight missing by product:", df.groupby("ProductCategory").ShipmentWeightKg.apply(lambda s: s.isna().mean()).round(4).to_dict())

# daily series
dc = df.groupby(["date", "OriginDCID"]).agg(util=("DCUtilizationPct", "first"), backlog=("DCBacklogShipments", "first"), n=("ShipmentID", "size")).reset_index()
car = df.groupby(["date", "CarrierID"]).agg(cap=("CarrierCapacityUtilizationPct", "first"), n=("ShipmentID", "size")).reset_index()
rt = df.groupby(["date", "RouteID"]).agg(traffic=("RouteTrafficIndex", "first"), precip=("ForecastPrecipitationMm", "first"), sev=("ForecastWeatherSeverity", "first"), n=("ShipmentID", "size"),
                                         dc=("OriginDCID", "first"), reg=("DestinationRegion", "first"), dist=("DistanceKm", "median")).reset_index()
rg = df.groupby(["date", "DestinationRegion"]).agg(temp=("ForecastTemperatureC", "first")).reset_index()
print("calendar coverage: days in data", df.date.nunique(), "of", (df.date.max() - df.date.min()).days + 1, "| DC-days", len(dc), "| carrier-days", len(car), "| route-days", len(rt), "| region-days", len(rg))


def interp_test(frame, key, col, label):
    """Mask each known value in turn (vectorised): estimate from previous/next day of the same entity."""
    out = []
    for _, g in frame.sort_values("date").groupby(key):
        s = g.set_index("date")[col].asfreq("D")
        prev, nxt = s.shift(1), s.shift(-1)
        est = pd.concat([prev, nxt], axis=1).mean(axis=1)
        ok = s.notna() & est.notna()
        out.append(pd.DataFrame({"true": s[ok], "est": est[ok], "prev": prev[ok].fillna(nxt[ok])}))
    o = pd.concat(out)
    print("  %-10s n=%d  sd(true)=%.3f  rmse(neighbour-mean)=%.3f  rmse(prev-day)=%.3f  corr=%.3f" % (label, len(o), o["true"].std(), np.sqrt(((o["true"] - o["est"]) ** 2).mean()), np.sqrt(((o["true"] - o["prev"]) ** 2).mean()), o[["true", "est"]].corr().iloc[0, 1]))


print("time-interpolation accuracy (leave-one-out on known values):")
interp_test(dc, "OriginDCID", "util", "DC util")
interp_test(dc, "OriginDCID", "backlog", "DC backlog")
interp_test(car, "CarrierID", "cap", "carrier cap")
interp_test(rt, "RouteID", "traffic", "traffic")
interp_test(rt, "RouteID", "precip", "precip")
interp_test(rg, "DestinationRegion", "temp", "temp")

print("\nutil vs backlog relation: corr", dc[["util", "backlog"]].corr().iloc[0, 1].round(3))
dc = dc.sort_values(["OriginDCID", "date"])
dc["util_prev"] = dc.groupby("OriginDCID").util.shift(1)
dc["backlog_prev"] = dc.groupby("OriginDCID").backlog.shift(1)
print("util autocorr lag1 %.3f | backlog autocorr lag1 %.3f" % (dc[["util", "util_prev"]].corr().iloc[0, 1], dc[["backlog", "backlog_prev"]].corr().iloc[0, 1]))
print("first days of DC01:\n", dc[dc.OriginDCID == "DC01"].head(12).to_string())

print("\ntraffic: variance decomposition (date effect / route effect)")
rt["tr_date"] = rt.groupby("date").traffic.transform("mean")
rt["tr_route"] = rt.groupby("RouteID").traffic.transform("mean")
rt["tr_dc"] = rt.groupby(["date", "dc"]).traffic.transform("mean")
rt["tr_reg"] = rt.groupby(["date", "reg"]).traffic.transform("mean")
print("  corr(traffic, date mean)=%.3f  route mean=%.3f  date-DC mean=%.3f  date-region mean=%.3f" % tuple(rt[["traffic", c]].corr().iloc[0, 1] for c in ["tr_date", "tr_route", "tr_dc", "tr_reg"]))
print("  traffic by dow:", rt.groupby(rt.date.dt.day_of_week).traffic.mean().round(3).to_dict())

print("\nprecip structure: route distance rank to guess each DC's home region")
home = rt.groupby(["dc", "reg"]).dist.median().reset_index().sort_values("dist").groupby("dc").first()
print(home.to_string())
home_map = home["reg"].to_dict()
intra = rt[rt.apply(lambda r: home_map[r.dc] == r.reg, axis=1)][["date", "reg", "precip", "sev"]].rename(columns={"precip": "p_reg", "sev": "sev_reg"})
intra = intra.groupby(["date", "reg"]).agg(p_reg=("p_reg", "first"), sev_reg=("sev_reg", "first")).reset_index()
print("regions with a home DC:", sorted(intra.reg.unique()))
rt["home"] = rt.dc.map(home_map)
m = rt.merge(intra.rename(columns={"reg": "home", "p_reg": "p_o", "sev_reg": "sev_o"}), on=["date", "home"], how="left").merge(intra.rename(columns={"p_reg": "p_d", "sev_reg": "sev_d"}), on=["date", "reg"], how="left")
m["p_max"] = m[["p_o", "p_d"]].max(axis=1)
ok = m.precip.notna() & m.p_o.notna() & m.p_d.notna()
print("  precip == max(home precip, dest precip): share exact %.4f (n=%d) | mean abs diff %.4f" % ((np.isclose(m.precip[ok], m.p_max[ok])).mean(), ok.sum(), (m.precip[ok] - m.p_max[ok]).abs().mean()))
sev_rank = {"Low": 0, "Moderate": 1, "Severe": 2}
m["sev_max"] = np.maximum(m.sev_o.map(sev_rank), m.sev_d.map(sev_rank))
ok2 = m.sev_o.notna() & m.sev_d.notna()
print("  severity == worse(home, dest): share %.4f" % (m.sev.map(sev_rank)[ok2] == m.sev_max[ok2]).mean())
tt = intra.merge(rg.rename(columns={"DestinationRegion": "reg"}), on=["date", "reg"], how="left")
print("  regional severity vs precip/temp:")
print(tt.groupby("sev_reg").agg(n=("p_reg", "size"), pmin=("p_reg", "min"), pmed=("p_reg", "median"), pmax=("p_reg", "max"), tmin=("temp", "min"), tmed=("temp", "median"), tmax=("temp", "max")).round(2))
tt["pbin"] = pd.cut(tt.p_reg, [-0.1, 2, 5, 8, 10, 12, 15, 20, 25, 30, 60])
tt["cold"] = tt.temp < 0
print(pd.crosstab([tt.pbin, tt.cold], tt.sev_reg))

print("\n=== 3. long-run drift: late rate by carrier x quarter, DC x quarter (train)")
T = T.copy()
T["q"] = T.ScheduledDispatchDateTime.dt.to_period("Q").astype(str)
print(T.pivot_table(index="CarrierID", columns="q", values="LateDelivery", aggfunc="mean").round(3).to_string())
print(T.pivot_table(index="OriginDCID", columns="q", values="LateDelivery", aggfunc="mean").round(3).to_string())
print(T.pivot_table(index="CarrierID", columns="q", values="ratio", aggfunc="mean").round(3).to_string())
print("\ncarrier share by quarter:")
print((T.pivot_table(index="CarrierID", columns="q", values="LateDelivery", aggfunc="size") / T.groupby("q").size()).round(3).to_string())
