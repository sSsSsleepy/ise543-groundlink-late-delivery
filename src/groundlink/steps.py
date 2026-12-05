"""Pipeline step implementations (pure functions of file paths). The Vertex AI components are thin wrappers."""
from __future__ import annotations

import json
import os
import platform
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

from . import prep
from .evaluate import best_f1, expected_f1_threshold, f1_at, prf
from .predictor import LateDeliveryPredictor, load_bundle, make_features, save_bundle

HOLIDAY_BACKTEST = ("2025-11-08", "2026-01-01")      # same calendar window as the prediction batch, one year earlier
RECENT_HOLDOUT = ("2026-09-15", "2026-11-08")        # last 54 days of history = length of the prediction window


# ----------------------------------------------------------------------------------------------
def integrate_data(shipments_uri: str, conditions_uri: str, out_path: str) -> dict:
    ship = pd.read_csv(shipments_uri)
    cond = pd.read_csv(conditions_uri)
    df, rep = prep.integrate(ship, cond)
    assert rep["joined_rows"] == rep["shipment_rows"] == rep["condition_rows"], f"join is not one-to-one: {rep}"
    df.to_parquet(out_path, index=False)
    rep.update(shipment_columns=int(ship.shape[1]), condition_columns=int(cond.shape[1]), joined_columns=int(df.shape[1]), has_outcome=bool("LateDelivery" in df.columns))
    return rep


def clean_and_validate(in_path: str, out_path: str) -> dict:
    raw = pd.read_parquet(in_path)
    clean = prep.clean_records(raw)
    rep: dict = {"rows": int(len(clean))}
    rep["category_labels_standardised"] = {c: int((raw[c].astype(str) != clean[c].astype(str)).sum()) for c in prep.CAT_COLS}
    rep["category_levels"] = {c: int(clean[c].nunique()) for c in prep.CAT_COLS}
    rep["missing_values"] = {c: int(clean[c].isna().sum()) for c in prep.NUM_SHIP + prep.NUM_COND if clean[c].isna().any()}
    rep["missing_snapshot_groups"] = {col: int(clean.groupby(["date", key])[col].apply(lambda s: s.isna().all()).sum()) for col, key in prep.SNAPSHOT_GRAIN.items()}
    span = (clean["PromisedDeliveryDateTime"] - clean["ScheduledDispatchDateTime"]).dt.total_seconds() / 3600
    rep["promise_equals_dispatch_plus_planned_share"] = float(np.isclose(span, clean["PlannedTransitHours"]).mean())
    plan_raw = (10 + 7 * clean["PlannedTransferCount"] + clean["DestinationType"].map(prep.DEST_ADD).astype(float) + clean["DistanceKm"] / prep.KM_PER_HOUR) * clean["ServiceLevel"].map(prep.SERVICE_MULT).astype(float)
    rep["planned_hours_formula_share"] = float((np.ceil(plan_raw / 6 - 1e-9) * 6 == clean["PlannedTransitHours"]).mean())
    rep["dispatch_start"], rep["dispatch_end"] = str(clean["ScheduledDispatchDateTime"].min()), str(clean["ScheduledDispatchDateTime"].max())
    if "LateDelivery" in clean.columns:
        rep["late_rate"] = float(clean["LateDelivery"].mean())
        rep["label_matches_timestamps_share"] = float(((clean["ActualDeliveryDateTime"] > clean["PromisedDeliveryDateTime"]).astype(int) == clean["LateDelivery"]).mean())
    assert clean["ShipmentID"].is_unique and rep["promise_equals_dispatch_plus_planned_share"] == 1.0
    clean.to_parquet(out_path, index=False)
    return rep


def fit_preprocessor(clean_path: str, out_path: str) -> dict:
    clean = pd.read_parquet(clean_path)
    art = prep.fit_artifacts(clean)
    joblib.dump(art, out_path, compress=3)
    return {"fitted_on_rows": int(len(clean)), "train_end": art["train_end"], "home_region": art["home_region"],
            "category_levels": {c: len(v) for c, v in art["categories"].items()}, "snapshot_history_rows": {k: int(len(v)) for k, v in art["tables"].items()}}


def engineer_features(clean_path: str, preprocessor_path: str, out_path: str) -> dict:
    clean = pd.read_parquet(clean_path)
    art = joblib.load(preprocessor_path)
    F = make_features(clean, art)
    F.to_parquet(out_path, index=False)
    cols = LateDeliveryPredictor.model_columns(F)
    return {"rows": int(len(F)), "features": int(len(cols)), "feature_names": cols, "nan_cells": int(F[cols].isna().sum().sum()),
            "imputed_snapshot_rows": int((F["flags_missing"] > 0).sum()), "preprocessor_train_end": art["train_end"]}


# ----------------------------------------------------------------------------------------------
def _metrics(y, p, thr) -> dict:
    y = np.asarray(y)
    out = prf(y, p >= thr)
    out.update(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)), threshold=float(thr), n=int(len(y)), late_rate=float(y.mean()),
               best_f1_any_threshold=best_f1(y, p)[0], f1_at_0_5=f1_at(y, p, 0.5), mean_probability=float(np.mean(p)))
    return out


def _fit(F, n_jobs):
    cats = {c: list(F[c].cat.categories) if str(F[c].dtype) == "category" else sorted(F[c].dropna().unique()) for c in prep.CAT_COLS}
    return LateDeliveryPredictor(cats, n_jobs=n_jobs).fit(F)


def backtest(features_path: str, out_dir: str, n_jobs: int = 8) -> dict:
    """Chronological backtests: train strictly on the past, score the following block with the batch decision rule."""
    os.makedirs(out_dir, exist_ok=True)
    F = pd.read_parquet(features_path).sort_values(["ScheduledDispatchDateTime", "ShipmentID"]).reset_index(drop=True)
    t = F["ScheduledDispatchDateTime"]
    y = F["LateDelivery"].to_numpy(dtype=int)
    rep: dict = {"splits": {}}
    for name, (a, b) in {"holiday_backtest": HOLIDAY_BACKTEST, "recent_holdout": RECENT_HOLDOUT}.items():
        tr, va = (t < a).to_numpy(), ((t >= a) & (t < b)).to_numpy()
        t0 = time.time()
        m = _fit(F[tr], n_jobs)
        mp = m.member_proba(F[va])
        p = m.predict_proba(F[va])
        thr = expected_f1_threshold(p)[0]                      # label-free decision rule, as used at inference
        rep["splits"][name] = {"train_rows": int(tr.sum()), "train_until": a, "validate_from": a, "validate_to": b, **_metrics(y[va], p, thr),
                               "members": {k: {"roc_auc": float(roc_auc_score(y[va], v)), "pr_auc": float(average_precision_score(y[va], v)), "best_f1": best_f1(y[va], v)[0]} for k, v in mp.items()},
                               "hours_rmse": float(np.sqrt(np.mean((F.loc[va, "actual_h"] - m.predict_hours(F[va])) ** 2))), "stack": m.stack_weights(), "seconds": time.time() - t0}
        pd.DataFrame({"ShipmentID": F.loc[va, "ShipmentID"].to_numpy(), "y": y[va], "p": p, **{"p_" + k: v for k, v in mp.items()}}).to_parquet(os.path.join(out_dir, f"{name}_predictions.parquet"), index=False)
        if name == "recent_holdout":
            fpr, tpr, cut = roc_curve(y[va], p)
            keep = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
            rep["recent_holdout_curves"] = {"confusion_matrix": confusion_matrix(y[va], p >= thr).tolist(), "fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist(), "thresholds": np.clip(cut[keep], 0, 1).tolist()}
    json.dump(rep, open(os.path.join(out_dir, "backtest_report.json"), "w"), indent=2, default=float)
    return rep


def train_final(features_path: str, preprocessor_path: str, backtest_report_path: str, model_dir: str, n_jobs: int = 8) -> dict:
    """Fit on the full history, derive the operating point from cross-fitted predictions, write the inference bundle."""
    F = pd.read_parquet(features_path).sort_values(["ScheduledDispatchDateTime", "ShipmentID"]).reset_index(drop=True)
    art = joblib.load(preprocessor_path)
    bt = json.load(open(backtest_report_path))
    pred = _fit(F, n_jobs)
    y = F["LateDelivery"].to_numpy(dtype=int)
    oof = pred.oof_
    hol = (F["HolidayDemandPeriod"] == 1).to_numpy()
    cv = {"all": _metrics(y, oof, expected_f1_threshold(oof)[0]), "holiday_rows": _metrics(y[hol], oof[hol], pred.threshold),
          "holiday_rows_best_threshold": _metrics(y[hol], oof[hol], best_f1(y[hol], oof[hol])[1]),
          "members_all": {k: {"roc_auc": float(roc_auc_score(y, v)), "pr_auc": float(average_precision_score(y, v)), "best_f1": best_f1(y, v)[0]} for k, v in pred.oof_members_.items()},
          "members_holiday_rows": {k: {"roc_auc": float(roc_auc_score(y[hol], v[hol])), "pr_auc": float(average_precision_score(y[hol], v[hol])), "best_f1": best_f1(y[hol], v[hol])[0]} for k, v in pred.oof_members_.items()}}
    grid = np.round(np.arange(0.05, 0.71, 0.025), 3)
    dec = pd.qcut(oof, 10, duplicates="drop")
    diag = {"blocked_cv": cv, "threshold_sweep_holiday_rows": [{"threshold": float(g), **prf(y[hol], oof[hol] >= g)} for g in grid],
            "threshold_sweep_all_rows": [{"threshold": float(g), **prf(y, oof >= g)} for g in grid],
            "calibration_deciles": [{"mean_predicted": float(oof[dec == iv].mean()), "observed": float(y[dec == iv].mean()), "n": int((dec == iv).sum())} for iv in dec.categories]}
    dh = pred.members["delay_hours"]
    meta = {"model_name": "groundlink-late-delivery", "trained_rows": int(len(F)), "train_start": str(F["ScheduledDispatchDateTime"].min()), "train_end": str(F["ScheduledDispatchDateTime"].max()),
            "features": pred.features, "stack": pred.stack_weights(), "fixed_threshold": pred.threshold, "batch_decision_policy": "expected_f1",
            "delay_hours_model": {"noise": dh.noise, "train_r2": dh.train_r2, "train_rmse_hours": dh.train_rmse, "n_terms": len(dh.columns)},
            "chronological_validation": {k: {m: v[m] for m in ("f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc", "threshold", "n")} for k, v in bt["splits"].items()},
            "blocked_cv": {k: cv[k] for k in ("all", "holiday_rows", "holiday_rows_best_threshold")}, "python": platform.python_version(),
            "libraries": {m.__name__: m.__version__ for m in (np, pd, joblib)}}
    save_bundle(model_dir, art, pred, meta)
    json.dump(diag, open(os.path.join(model_dir, "training_diagnostics.json"), "w"), indent=2, default=float)
    pd.DataFrame({"ShipmentID": F["ShipmentID"], "y": y, "p": oof, "holiday": hol.astype(int), **{"p_" + k: v for k, v in pred.oof_members_.items()}}).to_parquet(os.path.join(model_dir, "blocked_cv_predictions.parquet"), index=False)
    dh.coefficients().rename("hours").to_csv(os.path.join(model_dir, "delay_hours_coefficients.csv"))
    meta["diagnostics"] = diag
    return meta


# ----------------------------------------------------------------------------------------------
def batch_predict(features_path: str, model_dir: str, out_path: str, policy: str = "expected_f1") -> dict:
    F = pd.read_parquet(features_path)
    b = load_bundle(model_dir)
    pred = b["predictor"]
    assert list(LateDeliveryPredictor.model_columns(F)) == list(pred.features), "feature columns differ from the training schema"
    p = pred.predict_proba(F)
    yhat, thr = pred.decide(p, policy)
    out = pd.DataFrame({"ShipmentID": F["ShipmentID"], "ScheduledDispatchDateTime": F["ScheduledDispatchDateTime"], "late_probability": p,
                        "expected_transit_hours": pred.predict_hours(F), "planned_transit_hours": F["PlannedTransitHours"], "LateDeliveryPrediction": yhat})
    out.to_parquet(out_path, index=False)
    return {"rows": int(len(out)), "policy": policy, "threshold": thr, "fixed_threshold_in_bundle": float(pred.threshold), "predicted_late": int(yhat.sum()), "predicted_late_share": float(yhat.mean()),
            "mean_probability": float(p.mean()), "expected_f1_at_threshold": expected_f1_threshold(p)[1], "model_train_end": b["metadata"]["train_end"]}


def export_predictions(scored_path: str, joined_path: str, out_csv: str) -> dict:
    """Write the two-column submission file and verify it against the input batch."""
    s = pd.read_parquet(scored_path)
    ids = pd.read_parquet(joined_path, columns=["ShipmentID"])["ShipmentID"]
    sub = s[["ShipmentID", "LateDeliveryPrediction"]].copy()
    sub["LateDeliveryPrediction"] = sub["LateDeliveryPrediction"].astype(int)
    checks = {"rows": int(len(sub)), "input_shipments": int(len(ids)), "one_prediction_per_shipment": bool(sub["ShipmentID"].is_unique and set(sub["ShipmentID"]) == set(ids) and len(sub) == len(ids)),
              "columns": list(sub.columns), "values_are_binary": bool(sub["LateDeliveryPrediction"].isin([0, 1]).all()), "missing_predictions": int(sub["LateDeliveryPrediction"].isna().sum()),
              "predicted_late": int(sub["LateDeliveryPrediction"].sum()), "predicted_on_time": int((sub["LateDeliveryPrediction"] == 0).sum())}
    assert checks["one_prediction_per_shipment"] and checks["values_are_binary"] and checks["columns"] == ["ShipmentID", "LateDeliveryPrediction"]
    sub.to_csv(out_csv, index=False)
    return checks
