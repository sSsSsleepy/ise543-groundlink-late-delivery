"""Model zoo: run one named configuration through both validation schemes and a full-data fit.

usage: python zoo.py <config> [threads]
Saves out-of-fold and prediction-set scores to out/preds/<config>.npz and a metrics row to out/preds/<config>.json
"""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import forward_chaining, summarize, week_blocks  # noqa: E402

C = ROOT + "out/cache/"
OUT = ROOT + "out/preds/"
os.makedirs(OUT, exist_ok=True)
name = sys.argv[1]
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 8

Xtr = pd.read_parquet(C + "Xtr.parquet")
Xte = pd.read_parquet(C + "Xte.parquet")
meta = pd.read_parquet(C + "meta_tr.parquet")
gc = json.load(open(C + "groups.json"))
y = meta.LateDelivery.to_numpy()
ratio = meta.ratio.to_numpy()
t = meta.ScheduledDispatchDateTime
hol = (meta.HolidayDemandPeriod == 1).to_numpy()
CATS = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
F_RAW = gc["raw"]
F_CORE = gc["raw"] + gc["core"]
F_MAIN = gc["raw"] + gc["core"] + gc["lags"] + gc["network"]


def onehot_frames(cols):
    """Dense numeric design for linear / neural models: one-hot categoricals, median-filled numerics, standardised."""
    both = pd.concat([Xtr[cols], Xte[cols]], ignore_index=True)
    num = [c for c in cols if c not in CATS]
    D = pd.get_dummies(both, columns=[c for c in cols if c in CATS], dtype=float)
    return D.iloc[: len(Xtr)].reset_index(drop=True), D.iloc[len(Xtr):].reset_index(drop=True), num


def make(name):
    """Return (fit_predict(Xa, ya, Xb) -> scores, feature frame train, feature frame test)."""
    import lightgbm as lgb

    if name.startswith("lgb"):
        P = dict(n_estimators=700, learning_rate=0.03, num_leaves=24, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                 reg_lambda=10.0, cat_smooth=20, verbose=-1, n_jobs=NT)
        feats = F_MAIN
        target = "clf"
        if name == "lgb_raw":
            feats = F_RAW
        elif name == "lgb_core":
            feats = F_CORE
        elif name == "lgb_small":
            P.update(num_leaves=8, n_estimators=1500, learning_rate=0.03, min_child_samples=100)
        elif name == "lgb_stump":
            P.update(num_leaves=4, n_estimators=3000, learning_rate=0.03, min_child_samples=100)
        elif name == "lgb_big":
            P.update(num_leaves=63, n_estimators=500, learning_rate=0.02, min_child_samples=40)
        elif name == "lgb_onehot":
            P.update(max_cat_to_onehot=64)
        elif name == "lgb_balanced":
            P.update(class_weight="balanced")
        elif name == "lgb_spw2":
            P.update(scale_pos_weight=2.0)
        elif name == "lgb_linear":
            P.update(linear_tree=True, num_leaves=8, n_estimators=600, linear_lambda=1.0)
        elif name in ("lgb_reg_ratio", "lgb_reg_logratio", "lgb_reg_huber"):
            target = name
        Xa_, Xb_ = Xtr[feats], Xte[feats]

        def fp(Xa, ya, Xb, ra=None):
            if target == "clf":
                return lgb.LGBMClassifier(**P).fit(Xa, ya).predict_proba(Xb)[:, 1]
            if target == "lgb_reg_ratio":
                return lgb.LGBMRegressor(**P).fit(Xa, ra).predict(Xb)
            if target == "lgb_reg_logratio":
                return lgb.LGBMRegressor(**P).fit(Xa, np.log(ra)).predict(Xb)
            return lgb.LGBMRegressor(**dict(P, objective="huber", alpha=0.3)).fit(Xa, ra).predict(Xb)
        return fp, Xa_, Xb_

    if name.startswith("under"):
        # random undersampling of the majority class to 1:1, averaged over 5 bags
        P = dict(n_estimators=500, learning_rate=0.03, num_leaves=24, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, cat_smooth=20, verbose=-1, n_jobs=NT)

        def fp(Xa, ya, Xb, ra=None):
            rng = np.random.default_rng(0)
            pos = np.flatnonzero(ya == 1)
            neg = np.flatnonzero(ya == 0)
            out = np.zeros(len(Xb))
            for _ in range(5):
                idx = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
                out += lgb.LGBMClassifier(**P).fit(Xa.iloc[idx], ya[idx]).predict_proba(Xb)[:, 1] / 5
            return out
        return fp, Xtr[F_MAIN], Xte[F_MAIN]

    if name.startswith("xgb"):
        import xgboost as xgb
        P = dict(n_estimators=800, learning_rate=0.03, max_depth=5, min_child_weight=20, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, tree_method="hist",
                 enable_categorical=True, max_cat_to_onehot=64, n_jobs=NT, eval_metric="logloss")
        if name == "xgb_d3":
            P.update(max_depth=3, n_estimators=1500)
        if name == "xgb_d7":
            P.update(max_depth=7, n_estimators=500, min_child_weight=40)

        def fp(Xa, ya, Xb, ra=None):
            return xgb.XGBClassifier(**P).fit(Xa, ya).predict_proba(Xb)[:, 1]
        return fp, Xtr[F_MAIN], Xte[F_MAIN]

    if name.startswith("cat"):
        from catboost import CatBoostClassifier
        P = dict(iterations=800, learning_rate=0.08, depth=6, l2_leaf_reg=5.0, thread_count=NT, verbose=0, random_seed=0)
        if name == "cat_d4":
            P.update(depth=4, iterations=2500)
        if name == "cat_d8":
            P.update(depth=8, iterations=1000)
        A, B = Xtr[F_MAIN].copy(), Xte[F_MAIN].copy()
        for c in CATS:
            A[c] = A[c].astype(str)
            B[c] = B[c].astype(str)

        def fp(Xa, ya, Xb, ra=None):
            return CatBoostClassifier(**P, cat_features=CATS).fit(Xa, ya).predict_proba(Xb)[:, 1]
        return fp, A, B

    if name in ("rf", "et"):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        A, B, _ = onehot_frames(F_MAIN)
        A, B = A.fillna(A.median()), B.fillna(A.median())
        cls = RandomForestClassifier if name == "rf" else ExtraTreesClassifier

        def fp(Xa, ya, Xb, ra=None):
            return cls(n_estimators=300, min_samples_leaf=15, max_features=0.3, n_jobs=NT, random_state=0).fit(Xa, ya).predict_proba(Xb)[:, 1]
        return fp, A, B

    if name.startswith("logreg") or name == "mlp":
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        cols = F_RAW if name == "logreg_raw" else F_MAIN
        A, B, num = onehot_frames(cols)
        med = A.median()
        A, B = A.fillna(med), B.fillna(med)
        if name == "logreg_int":
            # physically motivated interactions: every delay driver scaled by the inverse planned duration
            inv = 24.0 / A["PlannedTransitHours"]
            invb = 24.0 / B["PlannedTransitHours"]
            base_cols = list(A.columns)
            A = pd.concat([A, A[base_cols].mul(inv, axis=0).add_prefix("inv_")], axis=1)
            B = pd.concat([B, B[base_cols].mul(invb, axis=0).add_prefix("inv_")], axis=1)

        def fp(Xa, ya, Xb, ra=None):
            if name == "mlp":
                m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-2, learning_rate_init=1e-3, max_iter=60, early_stopping=True, random_state=0))
            else:
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05 if name == "logreg_int" else 0.5, max_iter=2000))
            return m.fit(Xa, ya).predict_proba(Xb)[:, 1]
        return fp, A, B
    raise SystemExit("unknown config " + name)


fp, A, B = make(name)
t0 = time.time()
res = {"config": name, "n_feat": A.shape[1]}
oofs = {}
for scheme, splitter in (("fc", forward_chaining(t)), ("wb", week_blocks(t))):
    oof = np.full(len(y), np.nan)
    for fname, itr, iva in splitter:
        oof[iva] = fp(A[itr], y[itr], A[iva], ratio[itr])
    oofs[scheme] = oof
    ok = ~np.isnan(oof)
    s, sh = summarize(y[ok], oof[ok]), summarize(y[ok & hol], oof[ok & hol])
    for k in ("auc", "ap", "best_f1", "logloss", "f1_at_ef1_thr", "f1_at_0.5", "mean_p", "base_rate"):
        if k in s:
            res[f"{scheme}_{k}"] = s[k]
            res[f"{scheme}_hol_{k}"] = sh[k]
    print(scheme, {k: round(v, 4) for k, v in res.items() if k.startswith(scheme)}, "| %.0fs" % (time.time() - t0), flush=True)
test = fp(A, y, B, ratio)
res["seconds"] = time.time() - t0
np.savez(OUT + name + ".npz", fc=oofs["fc"], wb=oofs["wb"], test=test)
json.dump(res, open(OUT + name + ".json", "w"), indent=1)
print("done", name, "%.0fs" % res["seconds"], "| test mean score %.4f" % test.mean())
