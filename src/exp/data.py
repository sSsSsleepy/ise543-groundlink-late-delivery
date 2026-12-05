"""Experiment helper: load raw files, clean, and build the full label-free feature matrix once."""
from __future__ import annotations

import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from groundlink import prep  # noqa: E402

RAW = os.environ.get("GL_RAW", ROOT + "data/raw/")
OPTIONAL = ["weather", "lags", "network", "counts", "calendar"]


def load_clean():
    tr, rep_tr = prep.integrate(pd.read_csv(RAW + "shipment_summary_train.csv"), pd.read_csv(RAW + "dispatch_conditions_train.csv"))
    te, rep_te = prep.integrate(pd.read_csv(RAW + "shipment_summary_predict.csv"), pd.read_csv(RAW + "dispatch_conditions_predict.csv"))
    tr = prep.clean_records(tr).sort_values(["ScheduledDispatchDateTime", "ShipmentID"]).reset_index(drop=True)
    te = prep.clean_records(te).sort_values(["ScheduledDispatchDateTime", "ShipmentID"]).reset_index(drop=True)
    return tr, te


def full_matrix(tr, te, groups=("core",) + tuple(OPTIONAL), impute=True):
    """Features for train+predict in one pass. All transforms are label-free, so nothing leaks across folds."""
    art = prep.fit_artifacts(tr)
    both = pd.concat([tr, te], ignore_index=True)
    art_nohist = {k: v for k, v in art.items() if k != "tables"}  # `both` already contains the training history
    X = prep.build_features(both, art_nohist, groups=groups, impute=impute)
    return X.iloc[: len(tr)].reset_index(drop=True), X.iloc[len(tr):].reset_index(drop=True), art


def group_columns(tr, te):
    """Map each feature family to the columns it contributes."""
    art = prep.fit_artifacts(tr)
    art = {k: v for k, v in art.items() if k != "tables"}
    small = pd.concat([tr.tail(4000), te.head(2000)], ignore_index=True)
    raw = list(prep.build_features(small, art, groups=(), impute=True).columns)
    core = [c for c in prep.build_features(small, art, groups=("core",)).columns if c not in raw]
    out = {"raw": raw, "core": core}
    for g in OPTIONAL:
        out[g] = [c for c in prep.build_features(small, art, groups=(g,)).columns if c not in raw]
    return out
