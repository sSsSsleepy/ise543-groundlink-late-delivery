"""Run the GroundLink late-delivery workflow on one machine, without Google Cloud.

The script calls the step functions in src/groundlink/steps.py - the same functions the Vertex AI
pipeline components call - in the same order, and keeps every intermediate artifact in a local folder.

    python run_local.py                 all stages: prepare, backtest, train, predict, compare
    python run_local.py prepare         integrate, clean, fit the preprocessor, build features
    python run_local.py backtest        chronological backtests (2025 holiday season, last 54 days)
    python run_local.py train           final model on the full history, with blocked cross-validation
    python run_local.py predict         score the prediction batch and write the two-column CSV
    python run_local.py compare         set the local numbers next to the Vertex AI run

Several stages can be given at once (python run_local.py backtest train). Each stage reads the
artifacts of the stages before it from the output folder.

Options
    --data DIR     folder with the four course CSV files      (default: data/raw)
    --out DIR      folder for artifacts and results           (default: out/local)
    --jobs N       CPU threads; 8 is what the pipeline used   (default: 8)
    --policy P     batch decision rule: expected_f1 or fixed  (default: expected_f1)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

STAGES = ("prepare", "backtest", "train", "predict", "compare")
MIN_HOLDOUT_F1 = 0.45      # release gate of the training pipeline (holdout-f1-gate)
SPLIT_METRICS = ("f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc", "threshold")


class Paths:
    def __init__(self, data: str, out: str):
        self.data, self.out = data, out

    def __call__(self, *parts: str) -> str:
        return os.path.join(self.out, *parts)

    def raw(self, name: str) -> str:
        return os.path.join(self.data, name)


def need(path: str, stage: str):
    if not os.path.exists(path):
        sys.exit(f"missing {os.path.relpath(path)}: run `python run_local.py {stage}` first")


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path: str):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def head(title: str):
    print(f"\n=== {title} " + "=" * max(3, 76 - len(title)), flush=True)


def table(header: list, rows: list):
    cells = [[str(c) for c in r] for r in [header] + rows]
    width = [max(len(r[i]) for r in cells) for i in range(len(header))]
    for n, r in enumerate(cells):
        print("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))))
        if n == 0:
            print("  " + "  ".join("-" * w for w in width))
    sys.stdout.flush()


def split_rows(splits: dict) -> list:
    return [[name, f"{m['n']:,}", f"{m['late_rate']:.3f}"] + [f"{m[k]:.4f}" for k in SPLIT_METRICS] + [f"{m['f1_at_0_5']:.4f}"] for name, m in splits.items()]


SPLIT_HEADER = ["rows scored", "n", "late rate", "F1", "precision", "recall", "accuracy", "ROC AUC", "PR AUC", "cut-off", "F1 at 0.5"]


# ----------------------------------------------------------------------------------------------
def prepare(P: Paths):
    from groundlink import steps

    head("prepare: integrate, clean, fit preprocessor, build features")
    rep = steps.integrate_data(P.raw("shipment_summary_train.csv"), P.raw("dispatch_conditions_train.csv"), P("joined_train.parquet"))
    print(f"  joined {rep['joined_rows']:,} shipments one-to-one on ShipmentID ({rep['joined_columns']} columns)")
    rep = steps.clean_and_validate(P("joined_train.parquet"), P("clean_train.parquet"))
    print(f"  cleaned: late rate {rep['late_rate']:.4f}; planned-hours formula reproduced for {rep['planned_hours_formula_share']:.2%} of rows; "
          f"{sum(rep['category_labels_standardised'].values()):,} category labels standardised; {sum(rep['missing_values'].values()):,} missing cells")
    rep = steps.fit_preprocessor(P("clean_train.parquet"), P("preprocessor.joblib"))
    print(f"  preprocessor fitted on {rep['fitted_on_rows']:,} rows (history through {rep['train_end']})")
    rep = steps.engineer_features(P("clean_train.parquet"), P("preprocessor.joblib"), P("features_train.parquet"))
    print(f"  features: {rep['rows']:,} rows x {rep['features']} model columns, {rep['nan_cells']} empty cells")


def backtest(P: Paths, jobs: int):
    from groundlink import steps

    need(P("features_train.parquet"), "prepare")
    head("backtest: train on the past only, score the following block")
    rep = steps.backtest(P("features_train.parquet"), P("backtest"), n_jobs=jobs)
    table(SPLIT_HEADER, split_rows(rep["splits"]))
    print("  holiday_backtest: trained before 2025-11-08, scored 2025-11-08 to 2025-12-31 (the season of the prediction batch, one year earlier)")
    print("  recent_holdout:   trained before 2026-09-15, scored 2026-09-15 to 2026-11-07 (the last 54 days of history)")
    print("  cut-off = label-free expected-F1 rule, as used for the prediction batch; 'F1 at 0.5' is the default cut-off for comparison")


def train(P: Paths, jobs: int):
    from groundlink import steps

    need(P("backtest", "backtest_report.json"), "backtest")
    f1 = read_json(P("backtest", "backtest_report.json"))["splits"]["recent_holdout"]["f1"]
    head("train: final model on the full history")
    print(f"  quality gate: recent-holdout F1 {f1:.4f} against a minimum of {MIN_HOLDOUT_F1}")
    if f1 < MIN_HOLDOUT_F1:
        sys.exit("  gate not passed: the pipeline would stop here without training a release model")
    meta = steps.train_final(P("features_train.parquet"), P("preprocessor.joblib"), P("backtest", "backtest_report.json"), P("model"), n_jobs=jobs)
    dh, st = meta["delay_hours_model"], meta["stack"]
    print(f"  trained on {meta['trained_rows']:,} shipments, {len(meta['features'])} features")
    print(f"  delay-hours model: R2 {dh['train_r2']:.4f}, RMSE {dh['train_rmse_hours']:.2f} h, {dh['n_terms']} additive terms")
    print(f"  stacking weights (logit scale): delay-hours {st['delay_hours']:.3f}, logistic {st['logistic']:.3f}, boosted {st['boosted']:.3f}")
    print(f"  fixed cut-off stored for single-record predictions: {meta['fixed_threshold']:.4f}")
    print("  leave-time-blocks-out validation of the full model (cross-fitted):")
    table(SPLIT_HEADER, split_rows(meta["blocked_cv"]))


def predict(P: Paths, policy: str):
    import pandas as pd

    from groundlink import steps

    need(P("model", "model.joblib"), "train")
    head("predict: score the prediction batch with the stored model and preprocessing")
    steps.integrate_data(P.raw("shipment_summary_predict.csv"), P.raw("dispatch_conditions_predict.csv"), P("joined_predict.parquet"))
    steps.clean_and_validate(P("joined_predict.parquet"), P("clean_predict.parquet"))
    # the preprocessor comes from the model bundle: it is applied, never refitted
    steps.engineer_features(P("clean_predict.parquet"), P("model", "preprocessor.joblib"), P("features_predict.parquet"))
    rep = steps.batch_predict(P("features_predict.parquet"), P("model"), P("scored.parquet"), policy)
    chk = steps.export_predictions(P("scored.parquet"), P("joined_predict.parquet"), P("late_delivery_predictions.csv"))
    pd.read_parquet(P("scored.parquet")).drop(columns=["ScheduledDispatchDateTime"]).to_csv(P("scored_with_probabilities.csv"), index=False)
    write_json({**rep, **chk}, P("predict_report.json"))
    print(f"  {rep['rows']:,} shipments scored; {rep['predicted_late']:,} flagged late ({rep['predicted_late_share']:.1%}) at cut-off {rep['threshold']:.4f} ({policy})")
    print(f"  mean late probability {rep['mean_probability']:.4f}; expected F1 at this cut-off {rep['expected_f1_at_threshold']:.4f}")
    print(f"  one prediction per shipment: {chk['one_prediction_per_shipment']}; columns: {', '.join(chk['columns'])}")
    print(f"  wrote {os.path.relpath(P('late_delivery_predictions.csv'))}")


def compare(P: Paths):
    """Local results next to the Vertex AI runs documented in the report (out/pipeline_results.json)."""
    import numpy as np
    import pandas as pd

    need(P("predict_report.json"), "predict")
    ref = read_json(os.path.join(ROOT, "out", "pipeline_results.json"))
    art = lambda run, key: ref[run]["artifacts"][key]["metadata"]
    ev, tm, sc = art("training_run", "backtest-model.evaluation"), art("training_run", "train-final-model.training_metrics"), art("inference_run", "batch-predict.scoring_summary")
    bt = read_json(P("backtest", "backtest_report.json"))["splits"]
    meta = read_json(P("model", "metadata.json"))
    pr = read_json(P("predict_report.json"))
    rows = []
    for split in ("holiday_backtest", "recent_holdout"):
        rows += [(f"{split}: {k}", bt[split][k], ev[f"{split}.{k}"]) for k in SPLIT_METRICS]
    for split in ("holiday_rows", "all"):
        rows += [(f"blocked CV {split}: {k}", meta["blocked_cv"][split][k], tm[f"blocked_cv.{split}.{k}"]) for k in ("f1", "roc_auc", "pr_auc")]
    rows += [("fixed cut-off in the bundle", meta["fixed_threshold"], tm["fixed_threshold"]),
             ("prediction batch: cut-off", pr["threshold"], sc["threshold"]),
             ("prediction batch: flagged late", pr["predicted_late"], sc["predicted_late"]),
             ("prediction batch: mean probability", pr["mean_probability"], sc["mean_probability"]),
             ("prediction batch: expected F1", pr["expected_f1_at_threshold"], sc["expected_f1_at_threshold"])]
    head("compare: this machine against the Vertex AI run")
    fmt = lambda v: f"{v:,.0f}" if float(v) == int(v) and abs(v) > 1 else f"{v:.4f}"
    table(["result", "local", "Vertex AI", "difference"], [[n, fmt(a), fmt(b), f"{a - b:.1e}"] for n, a, b in rows])
    cloud = pd.read_csv(os.path.join(ROOT, "out", "submission", "scored_with_probabilities.csv")).set_index("ShipmentID")
    local = pd.read_csv(P("scored_with_probabilities.csv")).set_index("ShipmentID").reindex(cloud.index)
    dp = (local["late_probability"] - cloud["late_probability"]).abs()
    same = int((local["LateDeliveryPrediction"] == cloud["LateDeliveryPrediction"]).sum())
    print(f"\n  per-shipment late probability, local against Vertex AI: largest difference {dp.max():.2e}, mean difference {dp.mean():.2e}")
    print(f"  decisions identical for {same:,} of {len(cloud):,} shipments ({same / len(cloud):.2%})")
    summary = {"metrics": [{"result": n, "local": float(a), "vertex_ai": float(b)} for n, a, b in rows], "max_probability_difference": float(dp.max()),
               "mean_probability_difference": float(dp.mean()), "identical_decisions": same, "shipments": len(cloud),
               "python": sys.version.split()[0], "platform": sys.platform, "libraries": {m.__name__: m.__version__ for m in (np, pd)}}
    write_json(summary, P("comparison_with_vertex_ai.json"))


def main():
    ap = argparse.ArgumentParser(description="GroundLink late-delivery workflow on one machine (no Google Cloud needed).", epilog="stages: " + ", ".join(STAGES) + " (default: all, in this order)")
    ap.add_argument("stages", nargs="*", help="stages to run; default: all")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "raw"), help="folder with the four course CSV files")
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "local"), help="folder for artifacts and results")
    ap.add_argument("--jobs", type=int, default=8, help="CPU threads (default 8, the value used by the pipeline)")
    ap.add_argument("--policy", choices=("expected_f1", "fixed"), default="expected_f1", help="decision rule for the prediction batch")
    a = ap.parse_args()
    unknown = [s for s in a.stages if s not in STAGES]
    if unknown:
        ap.error(f"unknown stage {unknown}; choose from {', '.join(STAGES)}")
    stages = [s for s in STAGES if s in a.stages] if a.stages else list(STAGES)
    P = Paths(os.path.abspath(a.data), os.path.abspath(a.out))
    os.makedirs(P.out, exist_ok=True)
    t0 = time.time()
    for s in stages:
        t = time.time()
        {"prepare": lambda: prepare(P), "backtest": lambda: backtest(P, a.jobs), "train": lambda: train(P, a.jobs), "predict": lambda: predict(P, a.policy), "compare": lambda: compare(P)}[s]()
        print(f"  [{s} finished in {time.time() - t:.0f} s]", flush=True)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results are in {os.path.relpath(P.out)}")


if __name__ == "__main__":
    main()
