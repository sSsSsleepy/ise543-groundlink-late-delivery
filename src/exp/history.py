"""Historical delivery-performance features: do they help once leakage rules are respected?

A past shipment may inform a prediction only if its delivery was already known at the new shipment's dispatch.
Two serving situations are evaluated on forward-chaining folds:
  live   - outcomes keep arriving during the validation block (day-by-day operation)
  frozen - no outcome after the block start is available (the 54-day prediction batch)
"""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json, os, sys
import lightgbm as lgb
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import forward_chaining, summarize
C = ROOT + "out/cache/"
X = pd.read_parquet(C + "Xtr.parquet"); meta = pd.read_parquet(C + "meta_tr.parquet"); gc = json.load(open(C + "groups.json"))
y = meta.LateDelivery.to_numpy(); t = meta.ScheduledDispatchDateTime
tq = t.to_numpy().astype("datetime64[s]").astype(np.int64)                       # dispatch time (query), seconds
tk = tq + (meta.actual_h.to_numpy() * 3600).astype(np.int64)                     # time the outcome became known
ratio = meta.ratio.to_numpy()
KEYS = {"carrier": X.CarrierID.astype(str), "route": X.RouteID.astype(str), "dc": X.OriginDCID.astype(str),
        "carrier_route": X.CarrierID.astype(str) + "|" + X.RouteID.astype(str), "carrier_dc": X.CarrierID.astype(str) + "|" + X.OriginDCID.astype(str), "carrier_service": X.CarrierID.astype(str) + "|" + X.ServiceLevel.astype(str)}

def history(pool, query, window_days=None, prefix=""):
    """For every query row: count / late rate / mean ratio of pool rows with the same key whose outcome was known before the query's dispatch."""
    out = {}
    for name, key in KEYS.items():
        codes = pd.factorize(key)[0]
        n_ = np.zeros(len(y)); late_ = np.full(len(y), np.nan); rat_ = np.full(len(y), np.nan)
        for g in np.unique(codes):
            pi = np.flatnonzero(pool & (codes == g)); qi = np.flatnonzero(query & (codes == g))
            if len(pi) == 0 or len(qi) == 0:
                continue
            o = np.argsort(tk[pi]); kt = tk[pi][o]
            cl = np.concatenate([[0], np.cumsum(y[pi][o])]); cr = np.concatenate([[0], np.cumsum(ratio[pi][o])])
            hi = np.searchsorted(kt, tq[qi], side="left")
            lo = np.zeros_like(hi) if window_days is None else np.searchsorted(kt, tq[qi] - window_days * 86400, side="left")
            cnt = hi - lo
            n_[qi] = cnt
            with np.errstate(invalid="ignore", divide="ignore"):
                late_[qi] = np.where(cnt >= 20, (cl[hi] - cl[lo]) / cnt, np.nan)
                rat_[qi] = np.where(cnt >= 20, (cr[hi] - cr[lo]) / cnt, np.nan)
        out[f"{prefix}{name}_n"] = n_; out[f"{prefix}{name}_late"] = late_; out[f"{prefix}{name}_ratio"] = rat_
    return pd.DataFrame(out)

P = dict(n_estimators=700, learning_rate=0.03, num_leaves=24, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, cat_smooth=20, verbose=-1, n_jobs=12)
base_cols = gc["raw"] + gc["core"]
res = {k: np.full(len(y), np.nan) for k in ["baseline", "expanding_live", "expanding_frozen", "exp+trailing28_live", "exp+trailing28_frozen"]}
for name, tr, va in forward_chaining(t):
    allrows = tr | va
    H_tr = pd.concat([history(tr, tr), history(tr, tr, 28, "t28_")], axis=1)                                  # training rows: live history from earlier training outcomes
    H_live = pd.concat([history(allrows, va), history(allrows, va, 28, "t28_")], axis=1)                      # validation, outcomes keep arriving
    H_frozen = pd.concat([history(tr, va), history(tr, va, 28, "t28_")], axis=1)                              # validation, nothing new after the block start
    exp_cols = [c for c in H_tr.columns if not c.startswith("t28_")]
    res["baseline"][va] = lgb.LGBMClassifier(**P).fit(X.loc[tr, base_cols], y[tr]).predict_proba(X.loc[va, base_cols])[:, 1]
    for tag, cols in (("expanding", exp_cols), ("exp+trailing28", list(H_tr.columns))):
        A = pd.concat([X.loc[tr, base_cols].reset_index(drop=True), H_tr.loc[tr, cols].reset_index(drop=True)], axis=1)
        m = lgb.LGBMClassifier(**P).fit(A, y[tr])
        for mode, H in (("live", H_live), ("frozen", H_frozen)):
            B = pd.concat([X.loc[va, base_cols].reset_index(drop=True), H.loc[va, cols].reset_index(drop=True)], axis=1)
            res[f"{tag}_{mode}"][va] = m.predict_proba(B)[:, 1]
    print(name, "done", flush=True)
ok = ~np.isnan(res["baseline"]); hol = (meta.HolidayDemandPeriod == 1).to_numpy()
rows = []
for k, p in res.items():
    s, sh = summarize(y[ok], p[ok]), summarize(y[ok & hol], p[ok & hol])
    rows.append({"features": k, "roc_auc": s["auc"], "pr_auc": s["ap"], "best_f1": s["best_f1"], "logloss": s["logloss"], "holiday_roc_auc": sh["auc"], "holiday_pr_auc": sh["ap"], "holiday_best_f1": sh["best_f1"]})
tab = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(tab.round(4).to_string(index=False))
tab.to_csv(ROOT + "out/history_features.csv", index=False)
