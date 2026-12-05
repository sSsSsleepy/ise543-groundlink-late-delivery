import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import numpy as np, pandas as pd
from scipy.stats import spearmanr
d = pd.read_parquet(ROOT + "out/pkgtest/model/blocked_cv_predictions.parquet")
idn = d.ShipmentID.str[3:].astype(int)
print("ID range", idn.min(), idn.max(), "| spearman(ID, late) = %.4f (p=%.3f) | spearman(ID, late - p) = %.4f (p=%.3f)" % (*spearmanr(idn, d.y), *spearmanr(idn, d.y - d.p)))
print("late rate by ID decile:", d.y.groupby(pd.qcut(idn, 10)).mean().round(4).tolist())
print("residual by ID decile:", (d.y - d.p).groupby(pd.qcut(idn, 10)).mean().round(4).tolist())
import json
g = json.load(open(ROOT + "out/pkgtest/model/training_diagnostics.json"))
print("holiday threshold sweep:", [(r["threshold"], round(r["f1"], 4), round(r["flagged_share"], 3)) for r in g["threshold_sweep_holiday_rows"] if 0.2 <= r["threshold"] <= 0.42])
