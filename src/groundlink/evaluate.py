"""Validation splits and classification metrics for the late-delivery task."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

# forward-chaining blocks (~54 days each, the length of the prediction window); block 1 is the 2025 holiday season
FC_EDGES = ["2025-11-08", "2026-01-01", "2026-02-24", "2026-04-19", "2026-06-12", "2026-08-05", "2026-09-28", "2026-11-08"]
FC_NAMES = ["hol25", "jan26", "mar26", "may26", "jul26", "sep26", "oct26"]


def forward_chaining(t: pd.Series):
    """Train on everything dispatched before the block, validate on the block."""
    for name, a, b in zip(FC_NAMES, FC_EDGES[:-1], FC_EDGES[1:]):
        yield name, (t < a).to_numpy(), ((t >= a) & (t < b)).to_numpy()


def week_blocks(t: pd.Series, k: int = 6, block_days: int = 14):
    """Leave-time-blocks-out: consecutive 14-day blocks dealt round-robin into k folds."""
    blk = ((t - t.min()).dt.days // block_days).to_numpy()
    for f in range(k):
        yield f"blk{f}", blk % k != f, blk % k == f


def best_f1(y, p):
    """Best achievable F1 over all cut-offs -> (f1, threshold, share flagged)."""
    y = np.asarray(y)
    p = np.asarray(p)
    o = np.argsort(-p, kind="stable")
    tp = np.cumsum(y[o])
    k = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (k + y.sum())
    i = int(np.argmax(f1))
    return float(f1[i]), float(p[o][i]), float((i + 1) / len(y))


def f1_at(y, p, thr):
    y = np.asarray(y)
    yhat = np.asarray(p) >= thr
    tp = (yhat & (y == 1)).sum()
    return float(2 * tp / max(yhat.sum() + y.sum(), 1))


def prf(y, yhat):
    y = np.asarray(y).astype(bool)
    yhat = np.asarray(yhat).astype(bool)
    tp = (y & yhat).sum()
    prec = tp / max(yhat.sum(), 1)
    rec = tp / max(y.sum(), 1)
    return {"precision": float(prec), "recall": float(rec), "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
            "accuracy": float((y == yhat).mean()), "flagged_share": float(yhat.mean())}


def expected_f1_threshold(p):
    """Cut-off that maximises expected F1 when `p` are calibrated probabilities (no labels needed).

    Flagging the k most likely shipments gives E[F1] ~= 2*sum(top-k p) / (k + sum(p)).
    """
    p = np.asarray(p, dtype=float)
    o = np.argsort(-p, kind="stable")
    cs = np.cumsum(p[o])
    k = np.arange(1, len(p) + 1)
    ef1 = 2 * cs / (k + p.sum())
    i = int(np.argmax(ef1))
    return float(p[o][i]), float(ef1[i]), float((i + 1) / len(p))


def summarize(y, p) -> dict:
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    f1, thr, share = best_f1(y, p)
    out = {"auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)), "best_f1": f1, "best_thr": thr, "best_share": share}
    if p.min() >= 0 and p.max() <= 1:
        out["logloss"] = float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))
        t_e, _, _ = expected_f1_threshold(p)
        out["ef1_thr"] = t_e
        out["f1_at_ef1_thr"] = f1_at(y, p, t_e)
        out["f1_at_0.5"] = f1_at(y, p, 0.5)
        out["mean_p"] = float(p.mean())
        out["base_rate"] = float(y.mean())
    return out
