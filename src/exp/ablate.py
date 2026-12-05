"""Feature-family ablation with a fixed LightGBM configuration.

Two validation schemes: forward-chaining blocks (strictly chronological) and leave-time-blocks-out.
"""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from data import OPTIONAL, full_matrix, group_columns, load_clean
from groundlink.evaluate import forward_chaining, summarize, week_blocks

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)

tr, te = load_clean()
t0 = time.time()
Xtr, Xte, art = full_matrix(tr, te)
Xraw_nan, _, _ = full_matrix(tr, te, groups=(), impute=False)
gc = group_columns(tr, te)
print("feature build %.1fs | matrix %s | groups: %s" % (time.time() - t0, Xtr.shape, {k: len(v) for k, v in gc.items()}), flush=True)
y = tr.LateDelivery.to_numpy()
t = tr.ScheduledDispatchDateTime
hol = (tr.HolidayDemandPeriod == 1).to_numpy()

P = dict(n_estimators=700, learning_rate=0.03, num_leaves=24, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
         reg_lambda=10.0, cat_smooth=20, verbose=-1, n_jobs=16)

sets = {"raw_nan": None, "raw": gc["raw"], "core": gc["raw"] + gc["core"]}
for g in OPTIONAL:
    sets["core+" + g] = gc["raw"] + gc["core"] + gc[g]
sets["all"] = gc["raw"] + gc["core"] + [c for g in OPTIONAL for c in gc[g]]
sets["all-calendar"] = gc["raw"] + gc["core"] + [c for g in OPTIONAL if g != "calendar" for c in gc[g]]
only = sys.argv[1:]
rows = []
for name, cols in sets.items():
    if only and name not in only:
        continue
    X = Xraw_nan if cols is None else Xtr[cols]
    rec = {"set": name, "n_feat": X.shape[1]}
    for scheme, splitter in (("fc", forward_chaining(t)), ("wb", week_blocks(t))):
        oof = np.full(len(y), np.nan)
        for fname, itr, iva in splitter:
            m = lgb.LGBMClassifier(**P).fit(X[itr], y[itr])
            oof[iva] = m.predict_proba(X[iva])[:, 1]
        ok = ~np.isnan(oof)
        s = summarize(y[ok], oof[ok])
        sh = summarize(y[ok & hol], oof[ok & hol])
        rec.update({f"{scheme}_auc": s["auc"], f"{scheme}_ap": s["ap"], f"{scheme}_f1": s["best_f1"], f"{scheme}_ll": s["logloss"],
                    f"{scheme}_hol_auc": sh["auc"], f"{scheme}_hol_ap": sh["ap"], f"{scheme}_hol_f1": sh["best_f1"]})
        if scheme == "fc":
            first = ok & (t < "2026-01-01").to_numpy()
            rec["fc_hol25_f1"] = summarize(y[first], oof[first])["best_f1"]
            rec["fc_hol25_auc"] = summarize(y[first], oof[first])["auc"]
    rows.append(rec)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
res = pd.DataFrame(rows).set_index("set")
print(res.round(4).to_string())
res.to_csv(ROOT + "out/ablate.csv")
