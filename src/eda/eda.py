"""Exploratory data analysis for the GroundLink late-delivery project.

Writes report figures (PNG) and every number quoted in the report (eda_tables.json) to out/eda/.
"""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink import prep, viz  # noqa: E402
from groundlink.viz import AQUA, BASE, BLUE, INK, INK2, MUTED, ORANGE, SURFACE, plt  # noqa: E402

RAW = os.environ.get("GL_RAW", ROOT + "data/raw/")
OUT = os.environ.get("GL_EDA_OUT", ROOT + "out/eda/")
os.makedirs(OUT, exist_ok=True)
viz.setup()
T: dict = {}
pending = []  # bar draws are deferred until every panel of a figure has its final geometry


def flush(fig, name):
    for ax, pos, val, kw in pending:
        viz.bars(ax, pos, val, **kw)
    pending.clear()
    viz.save(fig, OUT + name)
    print("wrote", name, flush=True)


def hbar_panel(ax, labels, values, title, fmt=lambda v: viz.pct(v, 1), xmax=None, ref=None, ref_text=None, thick=9.0, color=BLUE, title_kw=None):
    values = np.asarray(values, dtype=float)
    ax.set_xlim(0, (xmax or np.nanmax(values)) * 1.22)
    viz.cat_axis(ax, labels, horizontal=True)
    ax.set_title(title, **(title_kw or {}))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt(v).replace(".0%", "%")))
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    if ref is not None:
        ax.axvline(ref, color=BASE, lw=1.0, zorder=2)
        if ref_text:
            ax.text(ref, 1.0, ref_text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)
    pending.append((ax, np.arange(len(values)), values, dict(label_fmt=fmt, thick_pt=thick, color=color)))


# ------------------------------------------------------------------------------------------------
# load
# ------------------------------------------------------------------------------------------------
st = pd.read_csv(RAW + "shipment_summary_train.csv")
dt = pd.read_csv(RAW + "dispatch_conditions_train.csv")
sp = pd.read_csv(RAW + "shipment_summary_predict.csv")
dp = pd.read_csv(RAW + "dispatch_conditions_predict.csv")
T["files"] = {n: {"rows": int(len(d)), "columns": int(d.shape[1])} for n, d in
              [("shipment_summary_train", st), ("dispatch_conditions_train", dt), ("shipment_summary_predict", sp), ("dispatch_conditions_predict", dp)]}
tr_raw, rep_tr = prep.integrate(st, dt)
te_raw, rep_te = prep.integrate(sp, dp)
T["integration"] = {"train": rep_tr, "predict": rep_te, "train_predict_id_overlap": int(len(set(st.ShipmentID) & set(sp.ShipmentID)))}
tr = prep.clean_records(tr_raw)
te = prep.clean_records(te_raw)
both = pd.concat([tr.assign(part="train"), te.assign(part="predict")], ignore_index=True)
y = tr.LateDelivery
base_rate = float(y.mean())
T["target"] = {"late": int(y.sum()), "on_time": int((1 - y).sum()), "late_rate": base_rate}
T["period"] = {"train": [str(tr.ScheduledDispatchDateTime.min()), str(tr.ScheduledDispatchDateTime.max()), int(tr.date.nunique())],
               "predict": [str(te.ScheduledDispatchDateTime.min()), str(te.ScheduledDispatchDateTime.max()), int(te.date.nunique())]}

# ------------------------------------------------------------------------------------------------
# data quality
# ------------------------------------------------------------------------------------------------
miss_cols = ["ShipmentWeightKg", "ShipmentVolumeM3", "DCUtilizationPct", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]
T["missing"] = {c: {"train_n": int(tr_raw[c].isna().sum()), "train_pct": float(tr_raw[c].isna().mean()), "predict_n": int(te_raw[c].isna().sum()), "predict_pct": float(te_raw[c].isna().mean())} for c in tr_raw.columns if c in te_raw.columns}
T["missing_rows_any"] = {"train": float(tr_raw[miss_cols].isna().any(axis=1).mean()), "predict": float(te_raw[miss_cols].isna().any(axis=1).mean())}
grain = {}
for col, key in prep.SNAPSHOT_GRAIN.items():
    g = both.groupby(["date", key])[col]
    share_na = g.apply(lambda s: s.isna().mean())
    grain[col] = {"entity": key, "groups": int(len(share_na)), "max_distinct_values_in_group": int(g.nunique().max()), "groups_all_missing": int((share_na == 1).sum()), "groups_partially_missing": int(((share_na > 0) & (share_na < 1)).sum())}
T["snapshot_grain"] = grain
variants = {}
for c in prep.CAT_COLS:
    raw_levels = pd.concat([tr_raw[c], te_raw[c]]).value_counts()
    clean_levels = both[c].nunique()
    bad = pd.concat([tr_raw[c], te_raw[c]]) != pd.concat([tr[c], te[c]])
    variants[c] = {"raw_levels": int(len(raw_levels)), "clean_levels": int(clean_levels), "rows_fixed": int(bad.sum())}
T["category_variants"] = variants
ex = pd.concat([tr_raw.DestinationType, te_raw.DestinationType]).value_counts()
T["category_example"] = {repr(k): int(v) for k, v in ex.items()}
T["consistency"] = {
    "promised_equals_dispatch_plus_planned": float(np.isclose((both.PromisedDeliveryDateTime - both.ScheduledDispatchDateTime).dt.total_seconds() / 3600, both.PlannedTransitHours).mean()),
    "late_equals_actual_after_promised": float(((tr.ActualDeliveryDateTime > tr.PromisedDeliveryDateTime).astype(int) == tr.LateDelivery).mean()),
    "actual_before_dispatch": int((tr.actual_h <= 0).sum()),
    "route_matches_dc_and_region": float((both.RouteID == "RT-" + both.OriginDCID + "-" + both.DestinationRegion.map({"Midwest": "MW", "Mountain": "MT", "Northeast": "NE", "Pacific": "PC", "South Central": "SC", "Southeast": "SE"})).mean()),
    "carrier_type_consistent": bool(both.groupby("CarrierID").CarrierType.nunique().max() == 1),
    "holiday_flag_constant_within_day": bool(both.groupby("date").HolidayDemandPeriod.nunique().max() == 1),
    "holiday_dates": [str(pd.Timestamp(d).date()) for d in (both[both.HolidayDemandPeriod == 1].groupby(both.date.dt.year).date.agg(["min", "max"]).to_numpy().ravel())],
}
plan_raw = (10 + 7 * both.PlannedTransferCount + both.DestinationType.map(prep.DEST_ADD).astype(float) + both.DistanceKm / prep.KM_PER_HOUR) * both.ServiceLevel.map(prep.SERVICE_MULT).astype(float)
T["consistency"]["planned_formula_exact_share"] = float((np.ceil(plan_raw / 6 - 1e-9) * 6 == both.PlannedTransitHours).mean())
dens = both.ShipmentWeightKg / both.ShipmentVolumeM3
wpp = both.ShipmentWeightKg / both.PackageCount
out_tab = {}
for c in ["ShipmentWeightKg", "ShipmentVolumeM3", "DistanceKm", "PackageCount", "DCBacklogShipments", "RouteTrafficIndex", "ForecastPrecipitationMm"]:
    s = both[c].dropna()
    q1, q3 = s.quantile([.25, .75])
    hi = q3 + 3 * (q3 - q1)
    out_tab[c] = {"p50": float(s.median()), "p99": float(s.quantile(.99)), "p999": float(s.quantile(.999)), "max": float(s.max()), "n_above_q3_plus_3iqr": int((s > hi).sum()), "fence": float(hi)}
T["outliers"] = out_tab
T["outlier_late_rate"] = {"weight_top1pct": float(tr[tr.ShipmentWeightKg > tr.ShipmentWeightKg.quantile(.99)].LateDelivery.mean()), "all": base_rate}
T["density"] = {"p001": float(dens.quantile(.001)), "p50": float(dens.median()), "p999": float(dens.quantile(.999)), "max": float(dens.max())}

# descriptive statistics
num_cols = prep.NUM_SHIP + prep.NUM_COND
desc = tr[num_cols].describe(percentiles=[.01, .25, .5, .75, .99]).T
desc["missing"] = tr[num_cols].isna().sum()
T["describe_train"] = json.loads(desc.round(3).to_json(orient="index"))
T["describe_predict"] = json.loads(te[num_cols].describe(percentiles=[.01, .25, .5, .75, .99]).T.round(3).to_json(orient="index"))
T["cat_freq"] = {c: {str(k): [int(v), float(v / len(tr)), float(tr.loc[tr[c] == k, "LateDelivery"].mean())] for k, v in tr[c].value_counts().items()} for c in prep.CAT_COLS}
T["late_by"] = {c: json.loads(tr.groupby(c).LateDelivery.agg(["mean", "size"]).round(4).to_json(orient="index")) for c in ["HolidayDemandPeriod", "PlannedTransferCount", "PackageCount"]}
T["ratio"] = {"median": float(tr.ratio.median()), "p80": float(tr.ratio.quantile(.8)), "p90": float(tr.ratio.quantile(.9)), "p99": float(tr.ratio.quantile(.99)),
              "delay_hours_when_late_median": float((tr.actual_h - tr.PlannedTransitHours)[y == 1].median()), "early_hours_when_on_time_median": float((tr.PlannedTransitHours - tr.actual_h)[y == 0].median())}
monthly = both.groupby(both.date.dt.strftime("%Y-%m")).agg(n=("ShipmentID", "size"), late=("LateDelivery", "mean"), util=("DCUtilizationPct", "mean"), backlog=("DCBacklogShipments", "mean"), cap=("CarrierCapacityUtilizationPct", "mean"),
                                                          traffic=("RouteTrafficIndex", "mean"), temp=("ForecastTemperatureC", "mean"), holiday=("HolidayDemandPeriod", "mean"))
T["monthly"] = json.loads(monthly.round(4).to_json(orient="index"))
seg = {"train_regular": tr[tr.HolidayDemandPeriod == 0], "train_holiday_2025": tr[tr.HolidayDemandPeriod == 1], "predict_window": te}
T["segments"] = {k: {"n": int(len(d)), "late_rate": (float(d.LateDelivery.mean()) if "LateDelivery" in d else None), **{c: float(d[c].mean()) for c in ["DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastTemperatureC", "ForecastPrecipitationMm", "HolidayDemandPeriod"]}} for k, d in seg.items()}
corr = tr[num_cols + ["LateDelivery"]].corr(method="spearman")
T["corr_with_late"] = corr["LateDelivery"].drop("LateDelivery").round(4).to_dict()

# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
HOL = [(pd.Timestamp("2025-11-15"), pd.Timestamp("2026-01-01")), (pd.Timestamp("2026-11-15"), pd.Timestamp("2027-01-01"))]
PRED = (te.date.min(), pd.Timestamp("2027-01-01"))


def shade_periods(ax, label=True):
    for a, b in HOL:
        ax.axvspan(a, b, color="#f3f3f3", zorder=0, lw=0)
    if label:
        ax.text(HOL[0][0] + (HOL[0][1] - HOL[0][0]) / 2, 0.985, "holiday demand\nperiod", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color=INK2, linespacing=1.15)


# fig 02: weekly late rate
wk = tr.set_index("ScheduledDispatchDateTime").LateDelivery.resample("W-SUN").agg(["mean", "size"])
wk = wk[wk["size"] >= 100]
fig, ax = plt.subplots(figsize=(10, 3.3))
shade_periods(ax)
ax.plot([PRED[0], PRED[1]], [0.012, 0.012], color=ORANGE, lw=3, solid_capstyle="butt", zorder=3)
ax.text(PRED[0] + (PRED[1] - PRED[0]) / 2, 0.028, "prediction window\n(no outcomes)", ha="center", va="bottom", fontsize=7.5, color=INK2, linespacing=1.15)
viz.line(ax, wk.index, wk["mean"], markers=False)
ax.axhline(base_rate, color=BASE, lw=1.0, zorder=2)
ax.text(pd.Timestamp("2026-12-30"), base_rate + 0.004, "average %s" % viz.pct(base_rate, 1), ha="right", va="bottom", fontsize=7.5, color=INK2)
ax.set_ylim(0, 0.40)
ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2027-01-01"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: viz.pct(v)))
ax.set_title("Weekly share of late deliveries, training period")
ax.grid(axis="x", visible=False)
flush(fig, "fig02_late_rate_weekly.png")

# fig 03: missing values
fig, ax = plt.subplots(figsize=(7.2, 3.3))
labs = miss_cols
ax.set_xlim(0, 0.05)
viz.cat_axis(ax, labs)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: viz.pct(v)))
ax.set_title("Share of shipments with a missing value")
pos = np.arange(len(labs))
pending.append((ax, pos - 0.19, [T["missing"][c]["train_pct"] for c in labs], dict(color=BLUE, thick_pt=7.0, label_fmt=lambda v: viz.pct(v, 1))))
pending.append((ax, pos + 0.19, [T["missing"][c]["predict_pct"] for c in labs], dict(color=ORANGE, thick_pt=7.0, label_fmt=lambda v: viz.pct(v, 1))))
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)], labels=["Training files", "Prediction files"], loc="lower right")
flush(fig, "fig03_missing_values.png")

# fig 04: weight / volume tails (log scale)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, c, unit in zip(axes, ["ShipmentWeightKg", "ShipmentVolumeM3"], ["kg", "m3"]):
    s = both[c].dropna()
    edges = np.logspace(np.log10(s.min()), np.log10(s.max()), 46)
    h, _ = np.histogram(s, edges)
    ax.bar(np.sqrt(edges[:-1] * edges[1:]), h, width=np.diff(edges) * 0.82, color=BLUE, zorder=3)
    ax.set_xscale("log")
    ax.set_title("%s (log scale)" % c)
    ax.set_ylabel("shipments")
    p999 = s.quantile(.999)
    viz.ref_line(ax, p999, "99.9th pct = %.3g %s\nmax = %.4g %s" % (p999, unit, s.max(), unit), horizontal=False, loc=0.97)
    ax.grid(axis="x", visible=False)
flush(fig, "fig04_weight_volume_tails.png")

# fig 05: numeric distributions
spec = [("DistanceKm", 40), ("PlannedTransitHours", None), ("PackageCount", None), ("DCUtilizationPct", 30), ("DCBacklogShipments", 37), ("CarrierCapacityUtilizationPct", 36),
        ("RouteTrafficIndex", 40), ("ForecastPrecipitationMm", 30), ("ForecastTemperatureC", 37)]
fig, axes = plt.subplots(3, 3, figsize=(10, 6.3))
for ax, (c, bins) in zip(axes.ravel(), spec):
    s = tr[c].dropna()
    if bins is None:
        vc = s.value_counts().sort_index()
        step = 6 if c == "PlannedTransitHours" else 1
        ax.bar(vc.index, vc.values, width=step * 0.72, color=BLUE, zorder=3)
    else:
        h, e = np.histogram(s, bins)
        ax.bar((e[:-1] + e[1:]) / 2, h, width=np.diff(e) * 0.8, color=BLUE, zorder=3)
    ax.set_title(c, fontweight="normal", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%dK" % (v / 1000) if v >= 10000 else "{:,.0f}".format(v)))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.xaxis.set_major_locator(plt.MaxNLocator(7, integer=True))
    ax.grid(axis="x", visible=False)
fig.suptitle("Distributions of numeric fields (training shipments)", x=0.01, ha="left", fontsize=10, fontweight="bold")
flush(fig, "fig05_numeric_distributions.png")

# fig 06: categorical frequencies
order = {"ServiceLevel": ["Economy", "Standard", "Expedited"], "CarrierType": ["National", "Regional", "Specialty"], "DestinationType": ["Urban", "Suburban", "Rural"],
         "ForecastWeatherSeverity": ["Low", "Moderate", "Severe"]}
fig, axes = plt.subplots(2, 4, figsize=(10, 5.6), gridspec_kw={"height_ratios": [1, 2.6]})
for ax, c in zip(axes.ravel(), ["ServiceLevel", "CarrierType", "DestinationType", "ForecastWeatherSeverity", "DestinationRegion", "OriginDCID", "ProductCategory", "CarrierID"]):
    vc = tr[c].value_counts(normalize=True)
    vc = vc.reindex(order[c]) if c in order else (vc.sort_index() if c in ("OriginDCID", "CarrierID") else vc)
    hbar_panel(ax, list(vc.index), vc.values, c, fmt=lambda v: viz.pct(v, 0), thick=7.5, title_kw=dict(fontweight="normal", fontsize=9))
fig.suptitle("Share of training shipments by category", x=0.01, ha="left", fontsize=10, fontweight="bold")
flush(fig, "fig06_categorical_frequencies.png")

# fig 07: late rate by category
fig, axes = plt.subplots(2, 4, figsize=(10, 5.6), gridspec_kw={"height_ratios": [1, 2.6]})
for ax, c in zip(axes.ravel(), ["ServiceLevel", "CarrierType", "DestinationType", "ForecastWeatherSeverity", "DestinationRegion", "OriginDCID", "ProductCategory", "CarrierID"]):
    r = tr.groupby(c).LateDelivery.mean()
    r = r.reindex(order[c]) if c in order else r.sort_values(ascending=False)
    hbar_panel(ax, list(r.index), r.values, c, fmt=lambda v: viz.pct(v, 0), ref=base_rate, thick=7.5, xmax=0.47, title_kw=dict(fontweight="normal", fontsize=9))
fig.suptitle("Share of late deliveries by category   (vertical line: overall %s)" % viz.pct(base_rate, 1), x=0.01, ha="left", fontsize=10, fontweight="bold")
flush(fig, "fig07_late_rate_by_category.png")

# fig 08: late rate vs numeric drivers
fig, axes = plt.subplots(3, 3, figsize=(10, 6.6), sharey=True)
panels = [("PlannedTransitHours", "values"), ("DistanceKm", 10), ("PlannedTransferCount", "values"), ("DCUtilizationPct", [40, 70, 75, 80, 85, 90, 95, 99.99, 100]), ("DCBacklogShipments", [-1, 0, 2, 5, 10, 15, 20, 30, 45, 120]),
          ("CarrierCapacityUtilizationPct", 10), ("RouteTrafficIndex", 10), ("ForecastPrecipitationMm", [-1, 0, 2, 5, 8, 11, 15, 20, 60]), ("ForecastTemperatureC", 10)]
for ax, (c, how) in zip(axes.ravel(), panels):
    d = tr[[c, "LateDelivery"]].dropna()
    if how == "values":
        g = d.groupby(c).LateDelivery.agg(["mean", "size"])
        g = g[g["size"] >= 200]
        x = g.index.to_numpy(dtype=float)
    else:
        b = pd.qcut(d[c], how, duplicates="drop") if isinstance(how, int) else pd.cut(d[c], how)
        g = d.groupby(b, observed=True).LateDelivery.agg(["mean", "size"])
        x = d.groupby(b, observed=True)[c].mean().to_numpy()
    viz.line(ax, x, g["mean"].to_numpy())
    ax.axhline(base_rate, color=BASE, lw=1.0, zorder=2)
    ax.set_title(c, fontweight="normal")
    ax.set_ylim(0, 0.46)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: viz.pct(v)))
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
fig.suptitle("Share of late deliveries across the range of each numeric driver   (horizontal line: overall %s)" % viz.pct(base_rate, 1), x=0.01, ha="left", fontsize=10, fontweight="bold")
flush(fig, "fig08_late_rate_vs_numeric.png")

# fig 09: planned hours formula (Standard service, urban destinations)
sub = both[(both.ServiceLevel == "Standard") & (both.DestinationType == "Urban")]
smp = sub.sample(6000, random_state=0)
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.scatter(smp.DistanceKm, smp.PlannedTransitHours, s=7, color=BLUE, alpha=0.35, lw=0, zorder=3)
for k in range(5):
    g = sub[sub.PlannedTransferCount == k]
    xs = np.array([g.DistanceKm.min(), g.DistanceKm.max()])
    ax.plot(xs, 10 + 7 * k + xs / prep.KM_PER_HOUR, color=INK, lw=1.0, zorder=4)
    ax.text(xs[1] + 40, 10 + 7 * k + xs[1] / prep.KM_PER_HOUR, "%d transfer%s" % (k, "" if k == 1 else "s"), fontsize=7.5, color=INK, va="center")
ax.set_xlim(0, 7700)
ax.set_xlabel("DistanceKm")
ax.set_ylabel("PlannedTransitHours")
ax.set_title("Planned transit = 10 h + 7 h per transfer + km / 68, rounded up to a 6-hour block\n(Standard service, urban destinations; lines show the value before rounding)", fontsize=9.5)
flush(fig, "fig09_planned_hours_formula.png")

# fig 10: actual / planned ratio by planned duration
g = tr.groupby("PlannedTransitHours").ratio
q = pd.DataFrame({"n": g.size(), "p10": g.quantile(.1), "p25": g.quantile(.25), "p50": g.median(), "p75": g.quantile(.75), "p90": g.quantile(.9)})
q = q[q.n >= 400]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.fill_between(q.index, q.p10, q.p90, color=BLUE, alpha=0.10, lw=0, zorder=2)
ax.fill_between(q.index, q.p25, q.p75, color=BLUE, alpha=0.16, lw=0, zorder=2)
viz.line(ax, q.index, q.p50)
ax.axhline(1.0, color=INK, lw=1.0, zorder=2)
ax.text(q.index.max(), 1.012, "late above this line", ha="right", va="bottom", fontsize=7.5, color=INK)
ax.text(q.index[1], q.p90.iloc[1] + 0.02, "10th-90th percentile", fontsize=7.5, color=INK2)
ax.text(q.index[4], q.p50.iloc[4] - 0.07, "median", fontsize=7.5, color=INK2)
ax.set_xlabel("PlannedTransitHours")
ax.set_ylabel("actual transit / planned transit")
ax.set_title("Short planned transits leave the least relative buffer")
ax.set_xticks(range(12, 121, 12))
flush(fig, "fig10_ratio_by_planned_hours.png")

# fig 11: carrier x DC heatmap
piv = tr.pivot_table(index="CarrierID", columns="OriginDCID", values="LateDelivery", aggfunc="mean")
fig, ax = plt.subplots(figsize=(7.2, 4.3))
viz.heatmap(ax, piv, vmin=0, vmax=0.65, cbar_label="share late")
ax.set_title("Share of late deliveries by carrier and origin DC  (blank: carrier does not serve the DC)")
flush(fig, "fig11_heatmap_carrier_dc.png")

# fig 12: planned-transfer x service heatmap and severity x holiday heatmap
fig, axes = plt.subplots(2, 1, figsize=(5.6, 4.0))
piv = tr.pivot_table(index="ServiceLevel", columns="PlannedTransferCount", values="LateDelivery", aggfunc="mean").reindex(["Economy", "Standard", "Expedited"])
piv.columns = ["%d transfers" % k if k != 1 else "1 transfer" for k in piv.columns]
viz.heatmap(axes[0], piv, vmin=0, vmax=0.6, cbar_label="share late")
axes[0].set_title("Service level x planned transfers")
piv = tr.pivot_table(index="HolidayDemandPeriod", columns="ForecastWeatherSeverity", values="LateDelivery", aggfunc="mean")[["Low", "Moderate", "Severe"]]
piv.index = ["Regular season", "Holiday period"]
viz.heatmap(axes[1], piv, vmin=0, vmax=0.6, cbar_label="share late")
axes[1].set_title("Season x forecast weather severity")
flush(fig, "fig12_heatmaps_interactions.png")

# fig 13: correlation matrix
short = {"PackageCount": "Packages", "ShipmentWeightKg": "Weight", "ShipmentVolumeM3": "Volume", "DistanceKm": "Distance", "PlannedTransferCount": "Transfers", "PlannedTransitHours": "PlannedHours",
         "DCUtilizationPct": "DCUtil", "DCBacklogShipments": "DCBacklog", "CarrierCapacityUtilizationPct": "CarrierCap", "RouteTrafficIndex": "Traffic", "ForecastPrecipitationMm": "Precip",
         "ForecastTemperatureC": "Temp", "HolidayDemandPeriod": "Holiday", "LateDelivery": "LateDelivery"}
cm = corr.rename(index=short, columns=short)
fig, ax = plt.subplots(figsize=(7.4, 5.4))
viz.heatmap(ax, cm, fmt="{:.2f}", cmap=viz.DIV_CMAP, vmin=-1, vmax=1, cbar_label="Spearman correlation")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
ax.set_title("Rank correlation among numeric fields and the outcome")
flush(fig, "fig13_correlation.png")

# fig 14: distribution shift (regular season vs 2025 holiday vs prediction window)
fig, axes = plt.subplots(2, 3, figsize=(10, 5.0))
groups = [("Training: regular season", seg["train_regular"], BLUE), ("Training: 2025 holiday period", seg["train_holiday_2025"], ORANGE), ("Prediction window", seg["predict_window"], AQUA)]
for ax, (c, lo, hi, nb) in zip(axes.ravel(), [("DCUtilizationPct", 40, 100, 30), ("DCBacklogShipments", 0, 100, 25), ("CarrierCapacityUtilizationPct", 45, 100, 28), ("RouteTrafficIndex", 0.75, 1.5, 30),
                                               ("ForecastTemperatureC", -13, 43, 28), ("PlannedTransitHours", 12, 150, 23)]):
    e = np.linspace(lo, hi, nb + 1)
    for lab, d, col in groups:
        h, _ = np.histogram(d[c].dropna().clip(lo, hi), e)
        ax.plot((e[:-1] + e[1:]) / 2, h / h.sum(), color=col, lw=1.6, label=lab, zorder=3)
    ax.set_title(c, fontweight="normal")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: viz.pct(v)))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
axes[0, 0].set_ylabel("share of shipments")
axes[1, 0].set_ylabel("share of shipments")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
fig.suptitle("The prediction window resembles the 2025 holiday period", x=0.01, ha="left", fontsize=10, fontweight="bold")
flush(fig, "fig14_shift_train_vs_predict.png")

# fig 15: weekly operating conditions and late rate
wkc = both.set_index("ScheduledDispatchDateTime").resample("W-SUN").agg({"LateDelivery": "mean", "DCBacklogShipments": "mean", "CarrierCapacityUtilizationPct": "mean", "RouteTrafficIndex": "mean", "ShipmentID": "size"})
wkc = wkc[wkc.ShipmentID >= 100]
fig, axes = plt.subplots(4, 1, figsize=(10, 6.4), sharex=True)
for ax, (c, ttl, fmt) in zip(axes, [("LateDelivery", "Share of late deliveries (training period only)", lambda v, _: viz.pct(v)), ("DCBacklogShipments", "Mean origin-DC backlog (shipments)", None),
                                    ("CarrierCapacityUtilizationPct", "Mean carrier capacity utilization (%)", None), ("RouteTrafficIndex", "Mean route traffic index", None)]):
    shade_periods(ax, label=(c == "LateDelivery"))
    viz.line(ax, wkc.index, wkc[c], markers=False)
    ax.set_title(ttl, fontweight="normal")
    if fmt:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.grid(axis="x", visible=False)
axes[0].set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2027-01-01"))
flush(fig, "fig15_weekly_conditions.png")

# fig 16: snapshot imputation example
art = prep.fit_artifacts(tr)
tabs = prep.daily_tables(both)
filled = prep.complete_tables(tabs, art["home_region"])
dcraw = tabs["dc"]
miss_days = dcraw[dcraw.DCUtilizationPct.isna()]
pick = miss_days.groupby("OriginDCID").size().idxmax()
md = miss_days[miss_days.OriginDCID == pick].date.sort_values()
best, best_n = None, 0
for d0 in md:
    n = ((md >= d0) & (md <= d0 + pd.Timedelta(days=45))).sum()
    if n > best_n:
        best, best_n = d0, n
lo, hi = best - pd.Timedelta(days=8), best + pd.Timedelta(days=53)
a = dcraw[(dcraw.OriginDCID == pick) & (dcraw.date >= lo) & (dcraw.date <= hi)].sort_values("date")
f = filled["dc"][(filled["dc"].OriginDCID == pick) & (filled["dc"].date >= lo) & (filled["dc"].date <= hi)].sort_values("date")
imp = f[f.date.isin(a[a.DCUtilizationPct.isna()].date)]
fig, ax = plt.subplots(figsize=(10, 3.0))
ax.plot(f.date, f.DCUtilizationPct, color=BLUE, lw=1.6, zorder=3)
ax.plot(a.date, a.DCUtilizationPct, ls="none", marker="o", ms=5.5, color=BLUE, mec=SURFACE, mew=1.2, label="Reported start-of-day snapshot", zorder=4)
ax.plot(imp.date, imp.DCUtilizationPct, ls="none", marker="o", ms=7.5, color=ORANGE, mec=SURFACE, mew=1.4, label="Missing snapshot, filled by time interpolation", zorder=5)
ax.set_title("DCUtilizationPct at %s: whole-day snapshots are missing and are rebuilt from the neighbouring days" % pick)
ax.legend(loc="lower right")
ax.grid(axis="x", visible=False)
flush(fig, "fig16_snapshot_imputation.png")
T["imputation_example"] = {"dc": pick, "window": [str(lo.date()), str(hi.date())], "missing_days": int(len(imp))}

# imputation accuracy: hide each known snapshot in turn and rebuild it from the neighbouring days
acc = {}
for tab, key, col in [("dc", "OriginDCID", "DCUtilizationPct"), ("car", "CarrierID", "CarrierCapacityUtilizationPct"), ("route", "RouteID", "RouteTrafficIndex"), ("region", "DestinationRegion", "ForecastTemperatureC")]:
    wide = prep._calendar(tabs[tab].pivot(index="date", columns=key, values=col).astype(float))
    est = (wide.shift(1) + wide.shift(-1)) / 2
    ok = wide.notna() & est.notna()
    err = (wide - est)[ok]
    acc[col] = {"rmse": float(np.sqrt(np.nanmean(err.to_numpy() ** 2))), "sd": float(np.nanstd(wide.to_numpy())), "corr": float(pd.concat([wide.stack(), est.stack()], axis=1).dropna().corr().iloc[0, 1])}
route = tabs["route"].copy()
route["home"] = route.OriginDCID.map(art["home_region"])
a_ = route[["date", "home", "ForecastPrecipitationMm"]].rename(columns={"home": "region"})
b_ = route[["date", "DestinationRegion", "ForecastPrecipitationMm"]].rename(columns={"DestinationRegion": "region"})
reg = pd.concat([a_, b_]).groupby(["date", "region"]).ForecastPrecipitationMm.min().rename("p")
m = route.merge(reg.rename("p_o"), left_on=["date", "home"], right_index=True).merge(reg.rename("p_d"), left_on=["date", "DestinationRegion"], right_index=True)
okp = m.ForecastPrecipitationMm.notna()
acc["ForecastPrecipitationMm"] = {"exact_share_max_of_regions": float(np.isclose(m.ForecastPrecipitationMm[okp], m[["p_o", "p_d"]].max(axis=1)[okp]).mean())}
T["imputation_accuracy"] = acc
T["home_region"] = art["home_region"]

# fig 17: day-of-week and hour patterns
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
dn = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow = tr.groupby(tr.ScheduledDispatchDateTime.dt.day_of_week).agg(n=("LateDelivery", "size"), late=("LateDelivery", "mean"), traffic=("RouteTrafficIndex", "mean"))
for ax, (c, ttl, fmt, top) in zip(axes, [("n", "Shipments by dispatch weekday", lambda v: "%.1fK" % (v / 1000), None), ("late", "Share late by dispatch weekday", lambda v: viz.pct(v, 0), 0.24), ("traffic", "Mean route traffic index by weekday", lambda v: "%.2f" % v, 1.3)]):
    v = dow[c].to_numpy()
    ax.set_ylim(0, (top or v.max() * 1.18))
    viz.cat_axis(ax, dn, horizontal=False)
    ax.set_title(ttl, fontweight="normal")
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    if c == "late":
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: viz.pct(v_)))
    if c == "n":
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: "%dK" % (v_ / 1000)))
    pending.append((ax, np.arange(7), v, dict(horizontal=False, thick_pt=12.0, label_fmt=fmt)))
flush(fig, "fig17_weekday_patterns.png")
T["weekday"] = json.loads(dow.round(4).to_json(orient="index"))
T["hour"] = tr.groupby(tr.ScheduledDispatchDateTime.dt.hour).LateDelivery.agg(["mean", "size"]).round(4).to_dict("index")

json.dump(T, open(OUT + "eda_tables.json", "w"), indent=1, default=str)
print("tables written;", len(os.listdir(OUT)), "files in", OUT)
