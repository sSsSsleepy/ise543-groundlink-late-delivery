"""Vertex AI Pipelines (KFP v2) components for the GroundLink late-delivery project.

Every component runs in the project image, which contains the `groundlink` package; the component
bodies only move artifacts in and out of the step functions in `groundlink.steps`.
"""
from typing import NamedTuple

from kfp import dsl
from kfp.dsl import Artifact, ClassificationMetrics, Dataset, Input, Markdown, Metrics, Model, Output

from gcp_config import IMAGE, PROJECT, REGION  # noqa: F401  (project settings; override with GL_* environment variables)


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def integrate_data(shipments_uri: str, conditions_uri: str, joined: Output[Dataset], integration_report: Output[Metrics]):
    """Read the Shipment Summary and Dispatch Conditions files and join them one-to-one on ShipmentID."""
    from groundlink import steps

    rep = steps.integrate_data(shipments_uri, conditions_uri, joined.path)
    for k, v in rep.items():
        integration_report.log_metric(k, float(v) if isinstance(v, (int, float, bool)) else str(v))
    joined.metadata.update({"rows": rep["joined_rows"], "columns": rep["joined_columns"], "source_shipments": shipments_uri, "source_conditions": conditions_uri})


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def clean_and_validate(joined: Input[Dataset], cleaned: Output[Dataset], quality_report: Output[Markdown], quality_metrics: Output[Metrics]):
    """Standardise category labels and timestamps; run the data-quality checks."""
    from groundlink import steps

    rep = steps.clean_and_validate(joined.path, cleaned.path)
    quality_metrics.log_metric("rows", rep["rows"])
    quality_metrics.log_metric("category_labels_standardised", sum(rep["category_labels_standardised"].values()))
    quality_metrics.log_metric("cells_missing", sum(rep["missing_values"].values()))
    quality_metrics.log_metric("planned_hours_formula_share", rep["planned_hours_formula_share"])
    quality_metrics.log_metric("promise_equals_dispatch_plus_planned_share", rep["promise_equals_dispatch_plus_planned_share"])
    if "late_rate" in rep:
        quality_metrics.log_metric("late_rate", rep["late_rate"])
        quality_metrics.log_metric("label_matches_timestamps_share", rep["label_matches_timestamps_share"])
    lines = ["# Data quality report", "", f"Rows: **{rep['rows']:,}** | dispatch window {rep['dispatch_start']} to {rep['dispatch_end']}", "",
             "| Check | Result |", "|---|---|",
             f"| ShipmentID unique | yes |",
             f"| Promise = dispatch + planned hours | {rep['promise_equals_dispatch_plus_planned_share']:.4%} |",
             f"| Planned-hours formula reproduced | {rep['planned_hours_formula_share']:.4%} |"]
    if "late_rate" in rep:
        lines += [f"| LateDelivery = (actual > promise) | {rep['label_matches_timestamps_share']:.4%} |", f"| Late rate | {rep['late_rate']:.4%} |"]
    lines += ["", "## Category labels standardised (rows changed)", "", "| Column | Rows fixed | Levels after cleaning |", "|---|---|---|"]
    lines += [f"| {c} | {n:,} | {rep['category_levels'][c]} |" for c, n in rep["category_labels_standardised"].items()]
    lines += ["", "## Missing values", "", "| Column | Missing cells | Whole (date, entity) snapshots missing |", "|---|---|---|"]
    lines += [f"| {c} | {n:,} | {rep['missing_snapshot_groups'].get(c, '-')} |" for c, n in rep["missing_values"].items()]
    with open(quality_report.path, "w") as f:
        f.write("\n".join(lines))
    cleaned.metadata.update({"rows": rep["rows"]})


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def fit_preprocessor(cleaned: Input[Dataset], preprocessor: Output[Artifact]):
    """Fit the preprocessing artifacts on training data: category levels, imputation values, snapshot history."""
    from groundlink import steps

    rep = steps.fit_preprocessor(cleaned.path, preprocessor.path)
    preprocessor.metadata.update({"fitted_on_rows": rep["fitted_on_rows"], "train_end": rep["train_end"], "home_region": str(rep["home_region"]), "format": "joblib"})


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def engineer_features(cleaned: Input[Dataset], preprocessor: Input[Artifact], features: Output[Dataset]):
    """Apply the fitted preprocessing (imputation, encodings, derived features). Never refits."""
    from groundlink import steps

    rep = steps.engineer_features(cleaned.path, preprocessor.path, features.path)
    features.metadata.update({"rows": rep["rows"], "features": rep["features"], "nan_cells": rep["nan_cells"], "imputed_snapshot_rows": rep["imputed_snapshot_rows"],
                              "preprocessor_train_end": rep["preprocessor_train_end"]})


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def backtest_model(features: Input[Dataset], backtest: Output[Artifact], evaluation: Output[Metrics], holdout_curves: Output[ClassificationMetrics],
                   evaluation_report: Output[Markdown]) -> NamedTuple("Outputs", [("holdout_f1", float), ("holiday_f1", float)]):
    """Chronological backtests: train strictly on the past, then score the 2025 holiday season and the last 54 days."""
    import os

    from groundlink import steps

    os.makedirs(backtest.path, exist_ok=True)
    rep = steps.backtest(features.path, backtest.path)
    for split, m in rep["splits"].items():
        for k in ("f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc", "threshold", "flagged_share", "late_rate", "n", "f1_at_0_5"):
            evaluation.log_metric(f"{split}.{k}", float(m[k]))
    c = rep["recent_holdout_curves"]
    holdout_curves.log_confusion_matrix(["On time", "Late"], c["confusion_matrix"])
    holdout_curves.log_roc_curve(c["fpr"], c["tpr"], c["thresholds"])
    lines = ["# Chronological backtests", "", "Models are fitted on shipments dispatched before the validation window only; the cut-off is the label-free expected-F1 rule used at inference.", "",
             "| Split | Train rows | Validation rows | Late rate | F1 | Precision | Recall | Accuracy | ROC AUC | PR AUC | Cut-off |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for split, m in rep["splits"].items():
        lines.append(f"| {split} ({m['validate_from']} to {m['validate_to']}) | {m['train_rows']:,} | {m['n']:,} | {m['late_rate']:.3f} | {m['f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['accuracy']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['threshold']:.3f} |")
    lines += ["", "## Member models (same splits)", "", "| Split | Member | ROC AUC | PR AUC | Best F1 |", "|---|---|---|---|---|"]
    for split, m in rep["splits"].items():
        for name, mm in m["members"].items():
            lines.append(f"| {split} | {name} | {mm['roc_auc']:.4f} | {mm['pr_auc']:.4f} | {mm['best_f1']:.4f} |")
    with open(evaluation_report.path, "w") as f:
        f.write("\n".join(lines))
    out = NamedTuple("Outputs", [("holdout_f1", float), ("holiday_f1", float)])
    return out(float(rep["splits"]["recent_holdout"]["f1"]), float(rep["splits"]["holiday_backtest"]["f1"]))


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def train_final_model(features: Input[Dataset], preprocessor: Input[Artifact], backtest: Input[Artifact], model: Output[Model], training_metrics: Output[Metrics], training_report: Output[Markdown]):
    """Fit members + stacking layer on the full history; bundle preprocessor, model and decision rule for inference."""
    import os

    from groundlink import steps

    meta = steps.train_final(features.path, preprocessor.path, os.path.join(backtest.path, "backtest_report.json"), model.path)
    training_metrics.log_metric("trained_rows", meta["trained_rows"])
    training_metrics.log_metric("n_features", len(meta["features"]))
    training_metrics.log_metric("fixed_threshold", meta["fixed_threshold"])
    training_metrics.log_metric("hours_model_r2", meta["delay_hours_model"]["train_r2"])
    training_metrics.log_metric("hours_model_rmse", meta["delay_hours_model"]["train_rmse_hours"])
    for split in ("all", "holiday_rows", "holiday_rows_best_threshold"):
        for k in ("f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc", "threshold"):
            training_metrics.log_metric(f"blocked_cv.{split}.{k}", float(meta["blocked_cv"][split][k]))
    st, nz = meta["stack"], meta["delay_hours_model"]["noise"]
    lines = ["# Final model", "", f"Trained on **{meta['trained_rows']:,}** shipments ({meta['train_start']} to {meta['train_end']}), {len(meta['features'])} features.", "",
             "## Leave-time-blocks-out validation of the full model (cross-fitted)", "", "| Rows | n | Late rate | F1 | Precision | Recall | Accuracy | ROC AUC | PR AUC | Cut-off |", "|---|---|---|---|---|---|---|---|---|---|"]
    for split in ("all", "holiday_rows", "holiday_rows_best_threshold"):
        m = meta["blocked_cv"][split]
        lines.append(f"| {split} | {m['n']:,} | {m['late_rate']:.3f} | {m['f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['accuracy']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['threshold']:.3f} |")
    lines += ["", "## Stacking layer (logit scale)", "", f"delay-hours {st['delay_hours']:.3f} | logistic {st['logistic']:.3f} | boosted {st['boosted']:.3f} | intercept {st['intercept']:.3f}", "",
              "## Delay-hours model", "", f"R2 {meta['delay_hours_model']['train_r2']:.4f}, RMSE {meta['delay_hours_model']['train_rmse_hours']:.2f} h, {meta['delay_hours_model']['n_terms']} additive terms; "
              f"noise: transit share b1={nz['b1']:.3f}, p0={nz['p0']:.2f} h, normal CV c={nz['c']:.3f}, gamma scale theta={nz['theta']:.2f} h", "",
              f"Fixed cut-off stored for online predictions: **{meta['fixed_threshold']:.4f}**; batch inference uses the expected-F1 rule."]
    with open(training_report.path, "w") as f:
        f.write("\n".join(lines))
    model.metadata.update({"framework": "groundlink.predictor (numpy/scipy + scikit-learn + lightgbm)", "train_end": meta["train_end"], "fixed_threshold": meta["fixed_threshold"],
                           "files": "preprocessor.joblib, model.joblib, metadata.json"})


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def register_model(model: Input[Model], project: str, location: str, display_name: str, serving_image: str, vertex_model: Output[Artifact]) -> NamedTuple("Outputs", [("model_resource_name", str)]):
    """Upload the bundle to Vertex AI Model Registry as a new version served by the project container."""
    from google.cloud import aiplatform

    aiplatform.init(project=project, location=location)
    existing = aiplatform.Model.list(filter=f'display_name="{display_name}"')
    m = aiplatform.Model.upload(display_name=display_name, parent_model=existing[0].resource_name if existing else None, artifact_uri=model.uri, serving_container_image_uri=serving_image,
                                serving_container_predict_route="/predict", serving_container_health_route="/health", serving_container_ports=[8080],
                                description="GroundLink late-delivery risk: delay-hours model stacked with logistic regression and boosted trees",
                                labels={"course": "ise543", "task": "late-delivery"})
    vertex_model.uri = f"https://{location}-aiplatform.googleapis.com/v1/{m.versioned_resource_name}"
    vertex_model.metadata.update({"resourceName": m.versioned_resource_name, "version": m.version_id, "artifact_uri": model.uri})
    out = NamedTuple("Outputs", [("model_resource_name", str)])
    return out(m.versioned_resource_name)


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def deploy_and_smoke_test(model_resource_name: str, joined: Input[Dataset], project: str, location: str, endpoint_display_name: str, machine_type: str,
                          endpoint: Output[Artifact], smoke_test: Output[Markdown]):
    """Deploy the registered model to an online endpoint and send a few real records through it."""
    import json

    import pandas as pd
    from google.cloud import aiplatform

    aiplatform.init(project=project, location=location)
    found = aiplatform.Endpoint.list(filter=f'display_name="{endpoint_display_name}"')
    ep = found[0] if found else aiplatform.Endpoint.create(display_name=endpoint_display_name)
    previous = [d.id for d in ep.list_models()]
    aiplatform.Model(model_resource_name).deploy(endpoint=ep, deployed_model_display_name="late-delivery", machine_type=machine_type, min_replica_count=1, max_replica_count=1, traffic_percentage=100)
    for d in previous:
        ep.undeploy(deployed_model_id=d)
    sample = pd.read_parquet(joined.path).tail(5)
    truth = sample["LateDelivery"].tolist() if "LateDelivery" in sample else None
    inst = json.loads(sample.drop(columns=[c for c in ("ActualDeliveryDateTime", "LateDelivery") if c in sample]).to_json(orient="records"))
    preds = ep.predict(instances=inst).predictions
    lines = ["# Endpoint smoke test", "", f"Endpoint: `{ep.resource_name}`", "", "| ShipmentID | late_probability | LateDeliveryPrediction | expected_transit_hours | actual outcome |", "|---|---|---|---|---|"]
    for i, p in enumerate(preds):
        lines.append(f"| {p['ShipmentID']} | {p['late_probability']:.4f} | {int(p['LateDeliveryPrediction'])} | {p['expected_transit_hours']:.2f} | {truth[i] if truth else '-'} |")
    with open(smoke_test.path, "w") as f:
        f.write("\n".join(lines))
    endpoint.uri = f"https://{location}-aiplatform.googleapis.com/v1/{ep.resource_name}"
    endpoint.metadata.update({"resourceName": ep.resource_name, "deployed_model": model_resource_name, "machine_type": machine_type})


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def resolve_registered_model(project: str, location: str, display_name: str, model: Output[Model], preprocessor: Output[Artifact]) -> NamedTuple("Outputs", [("model_resource_name", str)]):
    """Fetch the default version of the registered model and materialise its bundle for the scoring steps."""
    import os

    from google.cloud import aiplatform, storage

    aiplatform.init(project=project, location=location)
    m = aiplatform.Model.list(filter=f'display_name="{display_name}"')[0]
    bucket_name, _, prefix = m.uri[5:].partition("/")
    os.makedirs(model.path, exist_ok=True)
    for blob in storage.Client().list_blobs(bucket_name, prefix=prefix.rstrip("/") + "/"):
        name = os.path.basename(blob.name)
        if name:
            blob.download_to_filename(os.path.join(model.path, name))
            if name == "preprocessor.joblib":
                blob.download_to_filename(preprocessor.path)
    model.metadata.update({"resourceName": m.versioned_resource_name, "version": m.version_id, "source_artifact_uri": m.uri})
    preprocessor.metadata.update({"from_model": m.versioned_resource_name, "refit": "no - produced by the training pipeline"})
    out = NamedTuple("Outputs", [("model_resource_name", str)])
    return out(m.versioned_resource_name)


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def batch_predict(features: Input[Dataset], model: Input[Model], decision_policy: str, scored: Output[Dataset], scoring_summary: Output[Metrics]):
    """Score the batch with the trained model and apply the decision rule."""
    from groundlink import steps

    rep = steps.batch_predict(features.path, model.path, scored.path, decision_policy)
    for k in ("rows", "threshold", "predicted_late", "predicted_late_share", "mean_probability", "expected_f1_at_threshold", "fixed_threshold_in_bundle"):
        scoring_summary.log_metric(k, float(rep[k]))
    scored.metadata.update({"policy": rep["policy"], "threshold": rep["threshold"], "model_train_end": rep["model_train_end"]})


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def export_predictions(scored: Input[Dataset], joined: Input[Dataset], output_uri: str, predictions: Output[Dataset], output_checks: Output[Metrics]):
    """Write the two-column CSV (ShipmentID, LateDeliveryPrediction) and verify one prediction per shipment."""
    import os
    import shutil

    from groundlink import steps

    chk = steps.export_predictions(scored.path, joined.path, predictions.path)
    target = output_uri.replace("gs://", "/gcs/")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(predictions.path, target)
    for k in ("rows", "input_shipments", "one_prediction_per_shipment", "values_are_binary", "missing_predictions", "predicted_late", "predicted_on_time"):
        output_checks.log_metric(k, float(chk[k]))
    output_checks.log_metric("columns", ",".join(chk["columns"]))
    predictions.metadata.update({"format": "csv", "columns": ",".join(chk["columns"]), "copied_to": output_uri})
