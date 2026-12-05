"""Is the over-prediction an out-of-block effect or a property of the noise family? Compare in-sample vs held-out calibration."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink.evaluate import week_blocks
from groundlink.model import DelayHoursModel
from groundlink.predictor import LateDeliveryPredictor
from groundlink import prep
F = pd.read_parquet(ROOT + "out/pkgtest/features_train.parquet").sort_values(["ScheduledDispatchDateTime", "ShipmentID"]).reset_index(drop=True)
cols = LateDeliveryPredictor.model_columns(F); cats = {c: list(F[c].cat.categories) for c in prep.CAT_COLS}
y = F.LateDelivery.to_numpy(); P = F.PlannedTransitHours.to_numpy(); t = F.ScheduledDispatchDateTime
bands = [(0, 30), (30, 54), (54, 84), (84, 1e9)]
rows = []
for name, tr, va in list(week_blocks(t))[:3]:
    m = DelayHoursModel(cats).fit(F.loc[tr, cols], F.loc[tr, "actual_h"], y[tr])
    p_in, p_out = m.predict_proba(F.loc[tr, cols]), m.predict_proba(F.loc[va, cols])
    r_in = F.loc[tr, "actual_h"].to_numpy() - m.predict_hours(F.loc[tr, cols]); r_out = F.loc[va, "actual_h"].to_numpy() - m.predict_hours(F.loc[va, cols])
    rec = {"fold": name, "in_pred": p_in.mean(), "in_actual": y[tr].mean(), "out_pred": p_out.mean(), "out_actual": y[va].mean(), "in_res_mean": r_in.mean(), "out_res_mean": r_out.mean(), "in_res_sd": r_in.std(), "out_res_sd": r_out.std()}
    for lo, hi in bands:
        a_, b_ = (P[tr] >= lo) & (P[tr] < hi), (P[va] >= lo) & (P[va] < hi)
        rec[f"in[{lo},{hi:g})"] = "%.3f/%.3f" % (p_in[a_].mean(), y[tr][a_].mean()); rec[f"out[{lo},{hi:g})"] = "%.3f/%.3f" % (p_out[b_].mean(), y[va][b_].mean())
        rec[f"res_out[{lo},{hi:g})"] = round(float(r_out[b_].mean()), 3)
    rows.append(rec); print(rec, flush=True)
