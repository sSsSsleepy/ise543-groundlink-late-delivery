"""Stacking / calibration of the member models, cross-fitted over the time blocks."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os, sys
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import forward_chaining, summarize, week_blocks
pd.set_option("display.width", 260)
C = ROOT + "out/cache/"; OUT = ROOT + "out/preds/"
meta = pd.read_parquet(C + "meta_tr.parquet")
y = meta.LateDelivery.to_numpy(); P = meta.PlannedTransitHours.to_numpy(float); t = meta.ScheduledDispatchDateTime
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
sg = lambda z: 1 / (1 + np.exp(-z))
band = np.digitize(P, [30, 54, 84])
Bd = np.eye(4)[band][:, 1:]

def row(name, scheme, p, ok):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    s = summarize(y[ok], p[ok])
    sh = summarize(y[ok & hol], p[ok & hol]) if (ok & hol).sum() > 100 else {k_: float("nan") for k_ in s}
    return {"model": name, "scheme": scheme, "auc": s["auc"], "ap": s["ap"], "f1": s["best_f1"], "ll": s["logloss"], "f1@ef1": s["f1_at_ef1_thr"], "mean_p": s["mean_p"], "base": s["base_rate"],
            "hol_auc": sh["auc"], "hol_ap": sh["ap"], "hol_f1": sh["best_f1"], "hol_ll": sh["logloss"], "hol_f1@ef1": sh["f1_at_ef1_thr"], "hol_mean_p": sh["mean_p"]}

rows = []
for scheme in ("wb", "fc"):
    gn = np.load(OUT + "gn2_%s.npy" % scheme)
    zoo = {n: np.load(OUT + n + ".npz")[scheme] for n in ["logreg_raw", "lgb_small", "xgb_d3", "lgb_linear"]}
    ok = ~np.isnan(gn) & ~np.isnan(zoo["logreg_raw"])
    L = {"gn": lg(gn), "lr": lg(zoo["logreg_raw"]), "gb": lg(zoo["lgb_small"]), "xg": lg(zoo["xgb_d3"]), "ll": lg(zoo["lgb_linear"])}
    folds = list(week_blocks(t)) if scheme == "wb" else list(forward_chaining(t))
    def crossfit(make_X, fit_predict, min_prev=1):
        out = np.full(len(y), np.nan)
        X = make_X()
        for j, (_, tr, va) in enumerate(folds):
            if scheme == "wb":
                trn = ok & ~va
            else:
                prev = np.zeros(len(y), bool)
                for _, _, v2 in folds[:j]:
                    prev |= v2
                trn = ok & prev
                if j < min_prev:
                    continue
            out[va] = fit_predict(X[trn], y[trn], X[va])
        return out
    lr_fp = lambda A, b, Bv: LogisticRegression(C=10.0, max_iter=500).fit(A, b).predict_proba(Bv)[:, 1]
    def iso_fp(A, b, Bv):
        return IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(A[:, 0], b).predict(Bv[:, 0])
    def iso_band_fp(A, b, Bv):
        o = np.empty(len(Bv))
        for k in range(4):
            ma, mb = A[:, 1] == k, Bv[:, 1] == k
            o[mb] = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(A[ma, 0], b[ma]).predict(Bv[mb, 0])
        return o
    blend = 0.6 * L["gn"] + 0.2 * L["lr"] + 0.2 * L["gb"]
    cand = {
        "gn alone": sg(L["gn"]),
        "fixed blend .6 gn/.2 lr/.2 gb": sg(blend),
        "gn + platt": crossfit(lambda: L["gn"][:, None], lr_fp),
        "gn + platt by band": crossfit(lambda: np.column_stack([L["gn"], Bd, L["gn"][:, None] * Bd]), lr_fp),
        "stack LR(gn, lr, gb)": crossfit(lambda: np.column_stack([L["gn"], L["lr"], L["gb"]]), lr_fp),
        "stack LR(gn, lr, gb) + band": crossfit(lambda: np.column_stack([L["gn"], L["lr"], L["gb"], Bd, L["gn"][:, None] * Bd]), lr_fp),
        "stack LR(gn, lr, gb, xg, ll) + band": crossfit(lambda: np.column_stack([L["gn"], L["lr"], L["gb"], L["xg"], L["ll"], Bd, L["gn"][:, None] * Bd]), lr_fp),
        "stack LR(gn, lr) + band": crossfit(lambda: np.column_stack([L["gn"], L["lr"], Bd, L["gn"][:, None] * Bd]), lr_fp),
        "fixed blend + isotonic": crossfit(lambda: np.column_stack([blend, band]), iso_fp),
        "fixed blend + isotonic by band": crossfit(lambda: np.column_stack([blend, band]), iso_band_fp),
    }
    ok2 = ok & ~np.isnan(cand["stack LR(gn, lr, gb)"])
    for name, p in cand.items():
        rows.append(row(name, scheme, p, ok2))
    if scheme == "wb":
        A = np.column_stack([L["gn"], L["lr"], L["gb"], Bd, L["gn"][:, None] * Bd])
        m = LogisticRegression(C=10.0, max_iter=500).fit(A[ok], y[ok])
        print("stacker coefficients (gn, lr, gb, band offsets x3, gn-by-band x3):", np.round(m.coef_[0], 3), "intercept", round(float(m.intercept_[0]), 3))
        p = cand["stack LR(gn, lr, gb) + band"]
        for k, nm in enumerate(["[0,30)", "[30,54)", "[54,84)", "[84,inf)"]):
            print("  band %-9s pred %.4f actual %.4f" % (nm, p[band == k].mean(), y[band == k].mean()))
        dec = pd.qcut(p, 10)
        print(pd.DataFrame({"pred": pd.Series(p).groupby(dec, observed=True).mean(), "actual": pd.Series(y).groupby(dec, observed=True).mean()}).round(4).T.to_string())
        hp = p[hol]
        dech = pd.qcut(hp, 8)
        print("holiday rows:", pd.DataFrame({"pred": pd.Series(hp).groupby(dech, observed=True).mean(), "actual": pd.Series(y[hol]).groupby(dech, observed=True).mean()}).round(3).T.to_string())
print(pd.DataFrame(rows).round(4).to_string(index=False))
