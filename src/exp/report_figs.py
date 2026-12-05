"""Model-experiment tables and figures for the report (reads saved out-of-fold predictions; fits nothing)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink import viz  # noqa: E402
from groundlink.evaluate import best_f1, expected_f1_threshold, f1_at, prf  # noqa: E402
from groundlink.predictor import load_bundle  # noqa: E402
from groundlink.viz import AQUA, BASE, BLUE, INK, INK2, MUTED, ORANGE, SURFACE, plt  # noqa: E402

R = ROOT + "out/"
MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else R + "pkgtest/model/"
BT_DIR = sys.argv[2] if len(sys.argv) > 2 else R + "pkgtest/backtest/"
SCORED = sys.argv[3] if len(sys.argv) > 3 else R + "pkgtest/scored.parquet"
FEATS = sys.argv[4] if len(sys.argv) > 4 else R + "pkgtest/features_train.parquet"
OUT = R + "model_figs/"
os.makedirs(OUT, exist_ok=True)
viz.setup()
T: dict = {}

meta = pd.read_parquet(R + "cache/meta_tr.parquet")
y = meta.LateDelivery.to_numpy()
t = meta.ScheduledDispatchDateTime
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
hol25 = ((t >= "2025-11-08") & (t < "2026-01-01")).to_numpy()
cvp = pd.read_parquet(MODEL_DIR + "blocked_cv_predictions.parquet").set_index("ShipmentID").reindex(meta.ShipmentID)
assert (cvp.y.to_numpy() == y).all()
bt_h = pd.read_parquet(BT_DIR + "holiday_backtest_predictions.parquet").set_index("ShipmentID")
bt_r = pd.read_parquet(BT_DIR + "recent_holdout_predictions.parquet").set_index("ShipmentID")
bt = json.load(open(BT_DIR + "backtest_report.json"))
bundle = load_bundle(MODEL_DIR)
md = bundle["metadata"]


def m(yv, p, proba=True):
    f1, thr, share = best_f1(yv, p)
    d = {"roc_auc": float(roc_auc_score(yv, p)), "pr_auc": float(average_precision_score(yv, p)), "f1_best": f1, "thr_best": thr, **{k + "_best": v for k, v in prf(yv, p >= thr).items() if k in ("precision", "recall")}}
    if proba:
        d.update(f1_at_0_5=f1_at(yv, p, 0.5), logloss=float(log_loss(yv, np.clip(p, 1e-6, 1 - 1e-6))), mean_p=float(np.mean(p)))
    return d


zoo_spec = [
    ("Logistic regression (one-hot, raw fields)", "logreg_raw", "Linear model", True),
    ("Random forest (300 trees)", "rf", "Bagged trees", True),
    ("XGBoost, depth 5", "xgb", "Boosted trees", True),
    ("XGBoost, depth 3", "xgb_d3", "Boosted trees", True),
    ("CatBoost, depth 6", "cat", "Boosted trees", True),
    ("LightGBM, 24 leaves, raw fields", "lgb_raw", "Boosted trees", True),
    ("LightGBM, 24 leaves, + engineered features", "lgb_core", "Boosted trees", True),
    ("LightGBM, 24 leaves, + lag and network features", "lgb", "Boosted trees", True),
    ("LightGBM, 8 leaves", "lgb_small", "Boosted trees", True),
    ("LightGBM, linear leaves", "lgb_linear", "Boosted trees", True),
    ("LightGBM, class_weight = balanced", "lgb_balanced", "Imbalance handling", True),
    ("LightGBM, scale_pos_weight = 2", "lgb_spw2", "Imbalance handling", True),
    ("LightGBM, 1:1 undersampling (5 bags)", "under", "Imbalance handling", True),
    ("LightGBM regression on actual/planned ratio", "lgb_reg_ratio", "Regression target", False),
]
rows = []
for label, key, family, proba in zoo_spec:
    f = R + f"preds/{key}.npz"
    if not os.path.exists(f):
        print("missing", key)
        continue
    z = np.load(f)
    rows.append({"experiment": label, "family": family, "key": key, **{"cv_" + k: v for k, v in m(y, z["wb"], proba).items()}, **{"cvhol_" + k: v for k, v in m(y[hol], z["wb"][hol], proba).items()},
                 **{"bt_" + k: v for k, v in m(y[hol25], z["fc"][hol25], proba).items()}})
bth = bt_h.reindex(meta.ShipmentID[hol25])
for label, col_cv, col_bt, family in [("Delay-hours model (regression + Normal-Gamma noise)", "p_delay_hours", "p_delay_hours", "Delay-hours model"), ("Stacked ensemble (final)", "p", "p", "Stacked ensemble")]:
    rows.append({"experiment": label, "family": family, "key": col_cv, **{"cv_" + k: v for k, v in m(y, cvp[col_cv].to_numpy()).items()}, **{"cvhol_" + k: v for k, v in m(y[hol], cvp[col_cv].to_numpy()[hol]).items()},
                 **{"bt_" + k: v for k, v in m(y[hol25], bth[col_bt].to_numpy()).items()}})
E = pd.DataFrame(rows)
E.to_csv(OUT + "experiments.csv", index=False)
T["experiments"] = json.loads(E.round(4).to_json(orient="records"))
pd.set_option("display.width", 250)
print(E[["experiment", "cv_roc_auc", "cv_pr_auc", "cv_f1_best", "cvhol_roc_auc", "cvhol_pr_auc", "cvhol_f1_best", "bt_roc_auc", "bt_pr_auc", "bt_f1_best"]].round(4).to_string(index=False))

# ---- fig m01: experiment comparison (dot plot, holiday rows of the blocked CV) ---------------------------------------
show = E[~E.family.isin(["Imbalance handling", "Regression target"])].sort_values("cvhol_roc_auc").reset_index(drop=True)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1]})
for ax, (col, ttl) in zip(axes, [("cvhol_roc_auc", "ROC AUC"), ("cvhol_pr_auc", "PR AUC"), ("cvhol_f1_best", "F1 at best cut-off")]):
    v = show[col].to_numpy()
    cols_ = [BLUE if f in ("Stacked ensemble", "Delay-hours model") else MUTED for f in show.family]
    ax.hlines(np.arange(len(v)), v.min() - 0.002, v, color="#ececec", lw=1.0, zorder=1)
    ax.scatter(v, np.arange(len(v)), s=46, c=cols_, edgecolors=SURFACE, linewidths=1.4, zorder=3)
    for i, x in enumerate(v):
        ax.text(x + (v.max() - v.min()) * 0.06, i, "%.3f" % x, va="center", fontsize=7.5, color=INK)
    ax.set_xlim(v.min() - (v.max() - v.min()) * 0.15, v.max() + (v.max() - v.min()) * 0.32)
    ax.set_title(ttl, fontweight="normal")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
axes[0].set_yticks(np.arange(len(show)))
axes[0].set_yticklabels(show.experiment)
axes[0].tick_params(axis="y", labelcolor=INK)
fig.suptitle("Model experiments on holiday-period shipments (leave-time-blocks-out validation)", x=0.01, ha="left", fontsize=10, fontweight="bold")
viz.save(fig, OUT + "m01_experiments.png")

# ---- fig m02: threshold sweep ------------------------------------------------------------------------------------------
ph, yh = cvp.p.to_numpy()[hol], y[hol]
grid = np.arange(0.05, 0.701, 0.005)
sw = pd.DataFrame([{"thr": g, **prf(yh, ph >= g)} for g in grid])
thr_fixed = md["fixed_threshold"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for col, colr, lab in [("precision", ORANGE, "Precision"), ("recall", AQUA, "Recall"), ("f1", BLUE, "F1")]:
    ax.plot(sw.thr, sw[col], color=colr, lw=1.8 if col == "f1" else 1.5, zorder=3, label=lab)
    ax.text(sw.thr.iloc[-1] + 0.006, sw[col].iloc[-1], lab, va="center", fontsize=8, color=INK)
ax.axvline(thr_fixed, color=INK, lw=1.0, zorder=2)
ax.text(thr_fixed + 0.006, 0.97, "chosen cut-off %.3f\nF1 %.3f" % (thr_fixed, f1_at(yh, ph, thr_fixed)), va="top", fontsize=7.5, color=INK, linespacing=1.2)
ax.axvline(0.5, color=BASE, lw=1.0, zorder=2)
ax.text(0.506, 0.97, "default 0.5\nF1 %.3f" % f1_at(yh, ph, 0.5), va="top", fontsize=7.5, color=INK2, linespacing=1.2)
ax.set_xlim(0.05, 0.78)
ax.set_ylim(0, 1)
ax.set_xlabel("classification cut-off on predicted late probability")
ax.set_title("Precision, recall and F1 by cut-off (holiday-period shipments, cross-fitted)")
ax.legend(loc="lower left", ncol=3)
viz.save(fig, OUT + "m02_threshold_sweep.png")
T["threshold_sweep_holiday"] = json.loads(sw[np.isclose((sw.thr * 1000) % 25, 0) | np.isclose((sw.thr * 1000) % 25, 25)].round(4).to_json(orient="records"))
pa, ya = cvp.p.to_numpy(), y
T["threshold_sweep_all"] = [{"thr": float(g), **prf(ya, pa >= g)} for g in np.arange(0.1, 0.61, 0.05)]
T["operating"] = {"fixed_threshold": thr_fixed, "holiday_f1_at_fixed": f1_at(yh, ph, thr_fixed), "holiday_f1_at_0_5": f1_at(yh, ph, 0.5), "holiday_best_f1": best_f1(yh, ph)[0], "holiday_best_thr": best_f1(yh, ph)[1],
                  "all_f1_at_ef1": f1_at(ya, pa, expected_f1_threshold(pa)[0]), "all_ef1_thr": expected_f1_threshold(pa)[0], "all_f1_at_0_5": f1_at(ya, pa, 0.5), "all_best_f1": best_f1(ya, pa)[0]}

# ---- fig m03: PR and ROC curves, final vs boosted baseline -----------------------------------------------------------
base = np.load(R + "preds/lgb_raw.npz")["wb"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for p_, colr, lab in [(base[hol], ORANGE, "LightGBM on raw fields"), (ph, BLUE, "Stacked ensemble (final)")]:
    pr, rc, _ = precision_recall_curve(yh, p_)
    axes[0].plot(rc, pr, color=colr, lw=1.6, label="%s  (PR AUC %.3f)" % (lab, average_precision_score(yh, p_)), zorder=3)
    fp, tp, _ = roc_curve(yh, p_)
    axes[1].plot(fp, tp, color=colr, lw=1.6, label="%s  (ROC AUC %.3f)" % (lab, roc_auc_score(yh, p_)), zorder=3)
axes[0].axhline(yh.mean(), color=BASE, lw=1.0)
axes[0].text(0.99, yh.mean() + 0.012, "late rate %.1f%%" % (100 * yh.mean()), ha="right", fontsize=7.5, color=INK2)
axes[0].set_xlabel("recall"); axes[0].set_ylabel("precision"); axes[0].set_title("Precision-recall curve"); axes[0].set_ylim(0, 1.02); axes[0].legend(loc="upper right")
axes[1].plot([0, 1], [0, 1], color=BASE, lw=1.0)
axes[1].set_xlabel("false positive rate"); axes[1].set_ylabel("true positive rate"); axes[1].set_title("ROC curve"); axes[1].legend(loc="lower right")
viz.save(fig, OUT + "m03_pr_roc.png")

# ---- fig m04: calibration --------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.6, 3.9))
for p_, yv, colr, lab in [(pa, ya, BLUE, "All shipments"), (ph, yh, ORANGE, "Holiday period")]:
    q = pd.qcut(p_, 10, duplicates="drop")
    g = pd.DataFrame({"p": p_, "y": yv}).groupby(q, observed=True).mean()
    ax.plot(g.p, g.y, ls="none", marker="o", ms=7, color=colr, mec=SURFACE, mew=1.4, label=lab, zorder=3)
ax.plot([0, 0.75], [0, 0.75], color=BASE, lw=1.0, zorder=2)
ax.set_xlabel("mean predicted probability (decile)"); ax.set_ylabel("observed late share"); ax.set_title("Calibration of the final model")
ax.legend(loc="upper left")
viz.save(fig, OUT + "m04_calibration.png")
dq = pd.qcut(pa, 10, duplicates="drop")
T["calibration_all"] = json.loads(pd.DataFrame({"p": pa, "y": ya}).groupby(dq, observed=True).mean().round(4).reset_index(drop=True).to_json(orient="records"))

# ---- delay-hours model: drivers in hours, fit quality, noise ---------------------------------------------------------
F = pd.read_parquet(FEATS)
pred = bundle["predictor"]
dh = pred.members["delay_hours"]
X = F[pred.features]
mu = dh.predict_hours(X)
T["hours_model"] = {"r2": dh.train_r2, "rmse": dh.train_rmse, "noise": dh.noise, "n_terms": len(dh.columns), "stack": md["stack"]}
eff = []
co = dh.coefficients()
for c_ in co.index[co.index.str.startswith("carrier_")]:
    eff.append((c_.replace("carrier_", "Carrier ") + " vs CR01", co[c_]))
eff.append(("Severe vs low forecast weather", co["severity_Severe"]))
eff.append(("Moderate vs low forecast weather", co["severity_Moderate"]))
for col, lab in [("DCBacklogShipments", "DC backlog"), ("DCUtilizationPct", "DC utilization"), ("CarrierCapacityUtilizationPct", "Carrier capacity utilization"), ("RouteTrafficIndex", "Route traffic index"), ("ForecastPrecipitationMm", "Forecast precipitation")]:
    lo, hi = X[col].quantile(0.10), X[col].quantile(0.90)
    d_ = float(np.mean(dh.predict_hours(X.assign(**{col: hi})) - dh.predict_hours(X.assign(**{col: lo}))))
    eff.append(("%s: 90th vs 10th pct (%.3g vs %.3g)" % (lab, hi, lo), d_))
ef = pd.DataFrame(eff, columns=["driver", "hours"]).sort_values("hours", ascending=False).reset_index(drop=True)
T["hours_effects"] = json.loads(ef.round(3).to_json(orient="records"))
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.set_xlim(0, ef.hours.max() * 1.18)
viz.cat_axis(ax, list(ef.driver))
ax.set_xlabel("added transit hours")
ax.set_title("Delay drivers in the transit-hours model")
viz.bars(ax, np.arange(len(ef)), ef.hours.to_numpy(), label_fmt=lambda v: "+%.1f h" % v, thick_pt=8.0)
viz.save(fig, OUT + "m05_delay_drivers.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
rs = np.random.default_rng(0).choice(len(F), 9000, replace=False)
axes[0].scatter(mu[rs], F.actual_h.to_numpy()[rs], s=5, color=BLUE, alpha=0.25, lw=0, zorder=3)
axes[0].plot([0, 160], [0, 160], color=INK, lw=1.0, zorder=4)
axes[0].set_xlim(0, 160); axes[0].set_ylim(0, 200)
axes[0].set_xlabel("predicted transit hours"); axes[0].set_ylabel("actual transit hours")
axes[0].set_title("Transit-hours model: R2 = %.3f, RMSE = %.1f h" % (dh.train_r2, dh.train_rmse))
res = F.actual_h.to_numpy() - mu
Pl = F.PlannedTransitHours.to_numpy()
e = np.linspace(-30, 45, 61)
for mask, colr, lab in [(Pl <= 24, BLUE, "Planned transit up to 24 h"), (Pl >= 96, ORANGE, "Planned transit 96 h or more")]:
    hgt, _ = np.histogram(res[mask], e, density=True)
    axes[1].plot((e[:-1] + e[1:]) / 2, hgt, color=colr, lw=1.6, label="%s  (sd %.1f h, skew %.2f)" % (lab, res[mask].std(), pd.Series(res[mask]).skew()), zorder=3)
axes[1].set_xlabel("actual minus predicted transit hours"); axes[1].set_ylabel("density")
axes[1].set_title("Residual hours: skewed delays, wider for long plans")
axes[1].set_ylim(0, 0.118)
axes[1].legend(loc="upper right")
viz.save(fig, OUT + "m06_hours_model_fit.png")
T["residual_by_band"] = {lab: {"n": int(mk.sum()), "sd": float(res[mk].std()), "skew": float(pd.Series(res[mk]).skew())} for lab, mk in [("<=24h", Pl <= 24), ("30-48h", (Pl >= 30) & (Pl <= 48)), ("54-90h", (Pl >= 54) & (Pl <= 90)), (">=96h", Pl >= 96)]}

# ---- prediction batch ------------------------------------------------------------------------------------------------
if os.path.exists(SCORED):
    s = pd.read_parquet(SCORED)
    thr = float(s.loc[s.LateDeliveryPrediction == 1, "late_probability"].min())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    e = np.linspace(0, 1, 51)
    hgt, _ = np.histogram(s.late_probability, e)
    axes[0].bar((e[:-1] + e[1:]) / 2, hgt, width=0.02 * 0.8, color=BLUE, zorder=3)
    axes[0].axvline(thr, color=INK, lw=1.0)
    axes[0].text(thr + 0.012, 0.96, "cut-off %.3f\n%s flagged late (%.1f%%)" % (thr, format(int(s.LateDeliveryPrediction.sum()), ","), 100 * s.LateDeliveryPrediction.mean()), transform=axes[0].get_xaxis_transform(), va="top", fontsize=7.5, color=INK, linespacing=1.2)
    axes[0].set_xlabel("predicted late probability"); axes[0].set_ylabel("shipments"); axes[0].set_title("Prediction batch: score distribution")
    axes[0].grid(axis="x", visible=False)
    d = s.groupby(s.ScheduledDispatchDateTime.dt.floor("D")).agg(mean_p=("late_probability", "mean"), flagged=("LateDeliveryPrediction", "mean"), n=("ShipmentID", "size"))
    viz.line(axes[1], d.index, d.mean_p, color=BLUE, label="Mean predicted probability", markers=False)
    viz.line(axes[1], d.index, d.flagged, color=ORANGE, label="Share flagged late", markers=False)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: viz.pct(v)))
    axes[1].set_ylim(0, max(0.7, d.flagged.max() * 1.1))
    axes[1].set_title("Prediction batch by dispatch day")
    axes[1].legend(loc="upper left")
    axes[1].grid(axis="x", visible=False)
    plt.setp(axes[1].get_xticklabels(), rotation=0)
    axes[1].xaxis.set_major_locator(plt.MaxNLocator(6))
    viz.save(fig, OUT + "m07_prediction_batch.png")
    T["batch"] = {"rows": int(len(s)), "threshold": thr, "flagged": int(s.LateDeliveryPrediction.sum()), "flagged_share": float(s.LateDeliveryPrediction.mean()), "mean_p": float(s.late_probability.mean()),
                  "p_quantiles": {str(q): float(s.late_probability.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}}
T["chronological"] = bt["splits"]
T["blocked_cv"] = md["blocked_cv"]
if os.path.exists(R + "ablate.csv"):
    T["ablation"] = json.loads(pd.read_csv(R + "ablate.csv").round(4).to_json(orient="records"))
json.dump(T, open(OUT + "model_tables.json", "w"), indent=1, default=float)
print("figures:", sorted(os.listdir(OUT)))
