"""What does the noise look like?  Test: residual = Normal(sd ~ planned hours) + skewed delay whose spread tracks its mean."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
C = ROOT + "out/cache/"
X = pd.read_parquet(C + "Xtr.parquet"); meta = pd.read_parquet(C + "meta_tr.parquet")
a = meta.actual_h.to_numpy(); P = meta.PlannedTransitHours.to_numpy(float)
mu = np.load(ROOT + "out/preds/dist6_D2_wb.npy")  # placeholder to keep file order stable
def dm(cols): return pd.get_dummies(X[cols], dtype=float, drop_first=True)
def std(Z): Z = Z.astype(float); return ((Z - Z.mean()) / Z.std().replace(0, 1)).to_numpy()
svc = dm(["ServiceLevel"]); k = X.PlannedTransferCount.astype(float)
cap = X.CarrierCapacityUtilizationPct
main = pd.concat([svc, svc.mul(X.DistanceKm, axis=0).add_suffix("_x_dist"), svc.mul(k, axis=0).add_suffix("_x_k"), X[["DistanceKm", "PlannedTransferCount"]].astype(float),
                  pd.get_dummies(X.ServiceLevel.astype(str) + "_" + X.DestinationType.astype(str), dtype=float, drop_first=True), pd.Series(P, name="P"), dm(["CarrierID"]), dm(["RouteID"]), dm(["ForecastWeatherSeverity"]),
                  X[["HolidayDemandPeriod", "DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]].astype(float),
                  pd.get_dummies(X.dispatch_dow.astype(int), prefix="dow", dtype=float, drop_first=True),
                  pd.DataFrame({"c80": np.maximum(cap - 80, 0), "c85": np.maximum(cap - 85, 0), "c90": np.maximum(cap - 90, 0)})], axis=1)
Z = std(main); wt = 1.0 / (39.6 + (0.096 * P) ** 2)
m = Ridge(alpha=1.0).fit(Z, a, sample_weight=wt); fit = m.predict(Z); r = a - fit
R = pd.Series(r)
print("=== residual moments by planned hours")
g = R.groupby(P)
tab = pd.DataFrame({"n": g.size(), "var": g.var(), "sd": g.std(), "skew": g.skew(), "m3": g.apply(lambda s: ((s - s.mean()) ** 3).mean()), "min": g.min(), "q01": g.quantile(.01), "q05": g.quantile(.05), "q50": g.median(), "q95": g.quantile(.95), "q99": g.quantile(.99)})
print(tab[tab.n >= 300].round(2).to_string())
t_ = tab[tab.n >= 300]
A = np.column_stack([np.ones(len(t_)), t_.index.values ** 2]); w_ = t_.n.values
co = np.linalg.lstsq(A * np.sqrt(w_)[:, None], t_["var"].values * np.sqrt(w_), rcond=None)[0]
print("var ~ v1 + c^2 P^2: v1=%.2f (sd %.2f)  c=%.4f" % (co[0], np.sqrt(co[0]), np.sqrt(co[1])))
A = np.column_stack([np.ones(len(t_)), t_.index.values]); co2 = np.linalg.lstsq(A * np.sqrt(w_)[:, None], t_["var"].values * np.sqrt(w_), rcond=None)[0]
print("var ~ v1 + b P: v1=%.2f b=%.3f | weighted rmse quad %.2f lin %.2f" % (co2[0], co2[1], np.sqrt(np.average((t_["var"] - (co[0] + co[1] * t_.index.values ** 2)) ** 2, weights=w_)), np.sqrt(np.average((t_["var"] - (co2[0] + co2[1] * t_.index.values)) ** 2, weights=w_))))
print("m3 weighted mean %.1f -> exponential mean (m3/2)^(1/3) = %.2f" % (np.average(t_.m3, weights=w_), (np.average(t_.m3, weights=w_) / 2) ** (1 / 3)))

print("\n=== does the spread of the skewed part track the predicted additive delay? (short hauls, P <= 24)")
coefP = m.coef_[list(main.columns).index("P")] / main["P"].std()
delta = fit - coefP * P     # predicted hours beyond the planned-proportional base (up to a constant)
sh = P <= 24
d = pd.DataFrame({"delta": delta[sh], "r": r[sh], "P": P[sh]})
b = pd.qcut(d.delta, 10)
gg = d.groupby(b, observed=True)
print("P coefficient %.4f" % coefP)
print(pd.DataFrame({"n": gg.size(), "delta_mean": gg.delta.mean(), "resid_sd": gg.r.std(), "resid_var": gg.r.var(), "skew": gg.r.skew(), "q01": gg.r.quantile(.01), "q05": gg.r.quantile(.05), "q50": gg.r.median(), "q95": gg.r.quantile(.95), "min": gg.r.min()}).round(2).to_string())
print("\nsame for mid hauls (36 <= P <= 54)")
sh = (P >= 36) & (P <= 54)
d = pd.DataFrame({"delta": delta[sh], "r": r[sh]}); b = pd.qcut(d.delta, 10); gg = d.groupby(b, observed=True)
print(pd.DataFrame({"n": gg.size(), "delta_mean": gg.delta.mean(), "resid_sd": gg.r.std(), "resid_var": gg.r.var(), "skew": gg.r.skew(), "q05": gg.r.quantile(.05), "q50": gg.r.median(), "q95": gg.r.quantile(.95)}).round(2).to_string())

print("\n=== simplest cell: P=18 and P=24, carrier CR01, low severity, regular season: actual hours distribution")
for p_ in (18, 24, 48, 96):
    cell = (P == p_) & (X.CarrierID == "CR01").to_numpy() & (X.ForecastWeatherSeverity == "Low").to_numpy() & (X.HolidayDemandPeriod == 0).to_numpy()
    s = pd.Series(a[cell])
    print("  P=%d n=%d mean %.2f sd %.2f skew %.2f min %.2f q01 %.2f q05 %.2f q25 %.2f q50 %.2f q75 %.2f q95 %.2f q99 %.2f max %.2f | ratio to P: min %.3f q50 %.3f" % (p_, cell.sum(), s.mean(), s.std(), s.skew(), s.min(), s.quantile(.01), s.quantile(.05), s.quantile(.25), s.median(), s.quantile(.75), s.quantile(.95), s.quantile(.99), s.max(), s.min() / p_, s.median() / p_))
print("\n=== standardised residual shape by planned hours when scaled by sqrt(v1 + c^2 P^2)")
z = r / np.sqrt(co[0] + co[1] * P ** 2)
gz = pd.Series(z).groupby(pd.cut(P, [0, 18, 24, 30, 42, 54, 72, 96, 200]), observed=True)
print(pd.DataFrame({"n": gz.size(), "sd": gz.std(), "skew": gz.skew(), "q01": gz.quantile(.01), "q05": gz.quantile(.05), "q25": gz.quantile(.25), "q50": gz.median(), "q75": gz.quantile(.75), "q90": gz.quantile(.9), "q95": gz.quantile(.95), "q99": gz.quantile(.99)}).round(3).to_string())
