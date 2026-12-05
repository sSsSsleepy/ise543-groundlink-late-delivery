"""End-to-end smoke test of the groundlink package on local files (same functions the pipeline components call)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from groundlink import steps
from groundlink.predictor import load_bundle, score_records

RAW = ROOT + "data/raw/"; W = ROOT + "out/pkgtest/"; os.makedirs(W, exist_ok=True)
t0 = time.time()
print(steps.integrate_data(RAW + "shipment_summary_train.csv", RAW + "dispatch_conditions_train.csv", W + "joined_train.parquet"))
rep = steps.clean_and_validate(W + "joined_train.parquet", W + "clean_train.parquet"); print({k: v for k, v in rep.items() if not isinstance(v, dict)})
print(steps.fit_preprocessor(W + "clean_train.parquet", W + "preprocessor.joblib")["snapshot_history_rows"])
rep = steps.engineer_features(W + "clean_train.parquet", W + "preprocessor.joblib", W + "features_train.parquet"); print({k: v for k, v in rep.items() if k != "feature_names"}, "%.0fs" % (time.time() - t0))
if "--backtest" in sys.argv:
    os.makedirs(W + "backtest", exist_ok=True)
    bt = steps.backtest(W + "features_train.parquet", W + "backtest", n_jobs=12)
    print(json.dumps({k: {m: round(v[m], 4) for m in ("f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc", "threshold", "best_f1_any_threshold", "mean_probability", "late_rate")} for k, v in bt["splits"].items()}, indent=1))
    print("members:", json.dumps({k: {m: {q: round(x, 4) for q, x in mm.items()} for m, mm in v["members"].items()} for k, v in bt["splits"].items()}))
    print("stack:", json.dumps({k: v["stack"] for k, v in bt["splits"].items()}), "%.0fs" % (time.time() - t0))
else:
    json.dump({"splits": {}}, open(W + "backtest_report.json", "w"))
bt_path = W + "backtest/backtest_report.json" if "--backtest" in sys.argv else W + "backtest_report.json"
meta = steps.train_final(W + "features_train.parquet", W + "preprocessor.joblib", bt_path, W + "model", n_jobs=12)
print("final model:", json.dumps(meta["delay_hours_model"]), "threshold", meta["fixed_threshold"], "stack", json.dumps(meta["stack"]), "%.0fs" % (time.time() - t0))
print("blocked cv:", json.dumps({k: {m: round(v[m], 4) for m in ("f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc", "threshold", "mean_probability", "late_rate", "best_f1_any_threshold")} for k, v in meta["blocked_cv"].items()}, indent=1))
print("members:", json.dumps(meta["diagnostics"]["blocked_cv"]["members_all"]), json.dumps(meta["diagnostics"]["blocked_cv"]["members_holiday_rows"]))
print(steps.integrate_data(RAW + "shipment_summary_predict.csv", RAW + "dispatch_conditions_predict.csv", W + "joined_pred.parquet"))
steps.clean_and_validate(W + "joined_pred.parquet", W + "clean_pred.parquet")
print({k: v for k, v in steps.engineer_features(W + "clean_pred.parquet", W + "preprocessor.joblib", W + "features_pred.parquet").items() if k != "feature_names"})
print(steps.batch_predict(W + "features_pred.parquet", W + "model", W + "scored.parquet", "expected_f1"))
print(steps.export_predictions(W + "scored.parquet", W + "joined_pred.parquet", W + "late_delivery_predictions.csv"))
# online path: raw records -> score_records must reproduce the batch probabilities
b = load_bundle(W + "model")
raw = pd.read_parquet(W + "joined_pred.parquet")
s = pd.read_parquet(W + "scored.parquet").set_index("ShipmentID")
full = score_records(b, raw).set_index("ShipmentID")
print("batch vs score_records(full batch) max |dp| = %.2e" % np.abs(full.late_probability - s.late_probability.reindex(full.index)).max())
few = score_records(b, raw.head(3)).set_index("ShipmentID")
print("first 3 records scored alone vs in batch:", np.round(few.late_probability.to_numpy(), 5), np.round(s.late_probability.reindex(few.index).to_numpy(), 5))
one = json.loads(raw.head(1).to_json(orient="records"))
print("one JSON instance:", json.dumps(one[0])[:400])
print(score_records(b, pd.DataFrame(one)).to_dict("records"))
dh = b["predictor"].members["delay_hours"]; co = dh.coefficients()
print("hours-model coefficients (h):", co[[c for c in co.index if c.startswith(("planned", "severity", "carrier_CR0", "cap_over", "DC", "RouteTraffic", "Forecast", "Holiday"))]].round(3).to_dict())
print("total %.0fs" % (time.time() - t0))
