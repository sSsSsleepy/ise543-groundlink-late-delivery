"""Build the feature matrix once and cache it for the experiment scripts."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json

import numpy as np
import pandas as pd

from data import full_matrix, group_columns, load_clean
from groundlink import prep

OUT = ROOT + "out/cache/"
import os  # noqa: E402

os.makedirs(OUT, exist_ok=True)
tr, te = load_clean()
Xtr, Xte, art = full_matrix(tr, te)
gc = group_columns(tr, te)
Xtr.to_parquet(OUT + "Xtr.parquet")
Xte.to_parquet(OUT + "Xte.parquet")
meta_cols = ["ShipmentID", "ScheduledDispatchDateTime", "date", "HolidayDemandPeriod", "PlannedTransitHours"]
tr[meta_cols + ["LateDelivery", "actual_h", "ratio"]].to_parquet(OUT + "meta_tr.parquet")
te[meta_cols].to_parquet(OUT + "meta_te.parquet")
json.dump(gc, open(OUT + "groups.json", "w"), indent=1)
chk = prep.clean_records(pd.concat([tr, te]))
plan_raw = Xtr["plan_raw_hours"]
print("matrix", Xtr.shape, Xte.shape, "| NaN cells train/pred:", int(Xtr.isna().sum().sum()), int(Xte.isna().sum().sum()))
print("planned-hours formula exact for %.5f of train rows, %.5f of predict rows" % (
    (np.ceil(Xtr.plan_raw_hours / 6 - 1e-9) * 6 == Xtr.PlannedTransitHours).mean(), (np.ceil(Xte.plan_raw_hours / 6 - 1e-9) * 6 == Xte.PlannedTransitHours).mean()))
print("NaN by column (train):", Xtr.isna().sum()[lambda s: s > 0].to_dict())
print("NaN by column (pred):", Xte.isna().sum()[lambda s: s > 0].to_dict())
print({k: len(v) for k, v in gc.items()})
