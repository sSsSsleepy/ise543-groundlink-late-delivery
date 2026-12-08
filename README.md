# GroundLink late-delivery prediction

ISE 543 final project, Fall 2026, Group 7.

The model predicts at dispatch time whether a shipment will be delivered late. This repository contains the complete code and data of the project, in two forms that produce the same model:

- **Local workflow** (`run_local.py`): prepares the data, backtests the model, trains the final model and writes the prediction file on one machine. No cloud account is needed.
- **Google Cloud workflow** (`pipelines/`, `docker/`): the Vertex AI training pipeline, the batch-inference pipeline and the online endpoint that produced the results in the project report.

Both call the same functions in `src/groundlink`, so the local run is a faithful copy of what the pipelines do.

The four CSV files in `data/raw` are the datasets provided for the ISE 543 final project.

## Contents

1. [Results](#1-results)
2. [Repository layout](#2-repository-layout)
3. [Run locally](#3-run-locally)
4. [How the workflow maps to the code](#4-how-the-workflow-maps-to-the-code)
5. [Run on Google Cloud](#5-run-on-google-cloud)
6. [Serve the model locally](#6-serve-the-model-locally)
7. [EDA, experiments and notebooks](#7-eda-experiments-and-notebooks)
8. [Reproducibility](#8-reproducibility)
9. [Troubleshooting](#9-troubleshooting)

## 1. Results

Results of the Vertex AI runs of 3 December 2026 (the numbers in the report). Section 3 shows how to reproduce them locally.

| Validation | Shipments | F1 | Precision | Recall | Accuracy | ROC AUC | PR AUC | Cut-off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025 holiday backtest: trained before 2025-11-08, scored 2025-11-08 to 2025-12-31 | 9,791 | 0.596 | 0.509 | 0.719 | 0.754 | 0.809 | 0.615 | 0.308 |
| Recent holdout: trained before 2026-09-15, scored 2026-09-15 to 2026-11-07 | 7,408 | 0.530 | 0.449 | 0.645 | 0.799 | 0.819 | 0.511 | 0.264 |
| Blocked cross-validation, holiday-period shipments | 8,688 | 0.601 | 0.534 | 0.688 | 0.766 | 0.811 | 0.628 | 0.297 |
| Blocked cross-validation, all shipments | 89,713 | 0.521 | 0.455 | 0.609 | 0.805 | 0.813 | 0.521 | 0.260 |

Every cut-off is chosen without the labels of the shipments it is scored on. With the default cut-off of 0.5 the holiday backtest F1 would be 0.557.

Prediction batch (2026-11-08 to 2026-12-31): 10,001 shipments scored, 3,175 flagged late (31.7%) at cut-off 0.2905. The model's own estimate of F1 for this file is 0.581.

Model comparison on holiday-period shipments, leave-time-blocks-out validation (full table: `out/model_figs/experiments.csv`):

| Model | ROC AUC | PR AUC | F1 at best cut-off |
|---|---:|---:|---:|
| **Stacked ensemble (final model)** | 0.811 | 0.628 | 0.603 |
| Delay-hours model (regression + Normal-Gamma noise) | 0.810 | 0.627 | 0.606 |
| Logistic regression (one-hot, raw fields) | 0.809 | 0.623 | 0.602 |
| LightGBM, linear leaves | 0.808 | 0.616 | 0.596 |
| LightGBM, 8 leaves | 0.807 | 0.614 | 0.593 |
| XGBoost, depth 3 | 0.806 | 0.618 | 0.594 |
| LightGBM, 24 leaves, with lag and network features | 0.806 | 0.614 | 0.594 |
| XGBoost, depth 5 | 0.805 | 0.617 | 0.596 |
| LightGBM, 24 leaves, raw fields | 0.804 | 0.612 | 0.593 |
| LightGBM, 24 leaves, with engineered features | 0.804 | 0.614 | 0.593 |
| CatBoost, depth 6 | 0.801 | 0.611 | 0.586 |
| Random forest, 300 trees | 0.794 | 0.601 | 0.579 |

## 2. Repository layout

```
run_local.py               local workflow: prepare -> backtest -> train -> predict -> compare
requirements.txt           libraries for the local workflow (same versions as the pipeline image)
requirements-gcp.txt       adds the libraries that submit the Vertex AI pipelines
requirements-extra.txt     adds the libraries for EDA figures, experiments, notebooks and local serving

data/raw/                  the four course CSV files (training and prediction sets)

src/groundlink/            the package used by every workflow
    prep.py                integration, cleaning, snapshot reconstruction, preprocessor fitting, features
    model.py               delay-hours model: additive regression on transit hours + Normal-Gamma noise
    predictor.py           logistic and boosted members, cross-fitted stacking, decision rule, bundle save/load
    evaluate.py            time-based splits, metrics, expected-F1 cut-off
    steps.py               one function per pipeline step (called by run_local.py and by the components)
    serve.py               FastAPI prediction server (the container of the Vertex AI endpoint)
    viz.py                 plotting helpers
src/eda/eda.py             exploratory data analysis: figures and tables
src/exp/                   model experiments (section 7)
probe/                     early data-probing scripts

pipelines/                 Vertex AI Pipelines (Kubeflow Pipelines v2)
    gcp_config.py          project, region, bucket, image; override with GL_* environment variables
    components.py          pipeline components: thin wrappers around groundlink.steps
    pipelines.py           training and batch-inference pipeline definitions; compile and submit
    status.py              state of a pipeline run and of each task
    collect_results.py     collects run metadata and metrics from Vertex AI (out/pipeline_results.json)
    online_demo.py         sends prediction-batch records to the deployed endpoint
    make_alternates.py     prediction files at other cut-offs
docker/                    Dockerfile and requirements of the single image; make_context.py

notebooks/                 executed notebooks (EDA, model experiments) and the script that builds them
out/                       reference outputs of the runs documented in the report
    pipeline_results.json  run metadata and metrics collected from Vertex AI
    submission/            prediction file of the batch pipeline, with probabilities; alternates
    eda/, model_figs/      figures and tables
    local/                 created by run_local.py (not tracked by git)
```

## 3. Run locally

### 3.1 Requirements

- **Python 3.12 or 3.13**, 64-bit. Python 3.11 and older cannot install the pinned library versions.
- About 1 GB of disk for the environment, 8 GB of memory, no GPU.
- macOS only: LightGBM needs the OpenMP runtime, `brew install libomp`.

The local workflow was verified on Windows 11 with Python 3.13.2. The pipeline image runs Python 3.12 on Linux.

### 3.2 Set up

Windows (PowerShell):

```powershell
git clone https://github.com/sSsSsleepy/ise543-groundlink-late-delivery.git
cd ise543-groundlink-late-delivery
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS or Linux:

```bash
git clone https://github.com/sSsSsleepy/ise543-groundlink-late-delivery.git
cd ise543-groundlink-late-delivery
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, skip that line and write `.venv\Scripts\python.exe` wherever the commands below say `python`.

### 3.3 Run everything

```bash
python run_local.py
```

This runs five stages in order. The verified run took 15 minutes on a machine with 20 logical cores: 10 minutes for the backtests and 5 for the final model. On Vertex AI, with 8 vCPUs, the same two steps took 11 and 5 minutes including start-up. Its output:

```
=== prepare: integrate, clean, fit preprocessor, build features =================
  joined 89,713 shipments one-to-one on ShipmentID (27 columns)
  cleaned: late rate 0.1742; planned-hours formula reproduced for 100.00% of rows; 2,270 category labels standardised; 13,854 missing cells
  preprocessor fitted on 89,713 rows (history through 2026-11-07 22:45:00)
  features: 89,713 rows x 38 model columns, 0 empty cells
  [prepare finished in 8 s]

=== backtest: train on the past only, score the following block =================
  rows scored           n  late rate      F1  precision  recall  accuracy  ROC AUC  PR AUC  cut-off  F1 at 0.5
  ----------------  -----  ---------  ------  ---------  ------  --------  -------  ------  -------  ---------
  holiday_backtest  9,791      0.253  0.5957     0.5086  0.7190    0.7535   0.8087  0.6149   0.3083     0.5569
  recent_holdout    7,408      0.175  0.5295     0.4493  0.6446    0.7990   0.8191  0.5114   0.2635     0.4027
  holiday_backtest: trained before 2025-11-08, scored 2025-11-08 to 2025-12-31 (the season of the prediction batch, one year earlier)
  recent_holdout:   trained before 2026-09-15, scored 2026-09-15 to 2026-11-07 (the last 54 days of history)
  cut-off = label-free expected-F1 rule, as used for the prediction batch; 'F1 at 0.5' is the default cut-off for comparison
  [backtest finished in 608 s]

=== train: final model on the full history ======================================
  quality gate: recent-holdout F1 0.5295 against a minimum of 0.45
  trained on 89,713 shipments, 38 features
  delay-hours model: R2 0.8831, RMSE 8.89 h, 97 additive terms
  stacking weights (logit scale): delay-hours 0.578, logistic 0.288, boosted 0.184
  fixed cut-off stored for single-record predictions: 0.2974
  leave-time-blocks-out validation of the full model (cross-fitted):
  rows scored                       n  late rate      F1  precision  recall  accuracy  ROC AUC  PR AUC  cut-off  F1 at 0.5
  ---------------------------  ------  ---------  ------  ---------  ------  --------  -------  ------  -------  ---------
  all                          89,713      0.174  0.5212     0.4554  0.6092    0.8050   0.8133  0.5213   0.2598     0.3907
  holiday_rows                  8,688      0.257  0.6009     0.5336  0.6878    0.7657   0.8107  0.6277   0.2974     0.5305
  holiday_rows_best_threshold   8,688      0.257  0.6031     0.5635  0.6487    0.7810   0.8107  0.6277   0.3290     0.5305
  [train finished in 284 s]

=== predict: score the prediction batch with the stored model and preprocessing ===
  10,001 shipments scored; 3,175 flagged late (31.7%) at cut-off 0.2905 (expected_f1)
  mean late probability 0.2455; expected F1 at this cut-off 0.5809
  one prediction per shipment: True; columns: ShipmentID, LateDeliveryPrediction
  wrote out\local\late_delivery_predictions.csv
  [predict finished in 2 s]

=== compare: this machine against the Vertex AI run =============================
  result                               local  Vertex AI  difference
  ----------------------------------  ------  ---------  ----------
  holiday_backtest: f1                0.5957     0.5957     0.0e+00
  holiday_backtest: precision         0.5086     0.5086     0.0e+00
  holiday_backtest: recall            0.7190     0.7190     0.0e+00
  holiday_backtest: accuracy          0.7535     0.7535     0.0e+00
  holiday_backtest: roc_auc           0.8087     0.8087     0.0e+00
  holiday_backtest: pr_auc            0.6149     0.6149     0.0e+00
  holiday_backtest: threshold         0.3083     0.3083     3.4e-13
  recent_holdout: f1                  0.5295     0.5295     0.0e+00
  recent_holdout: precision           0.4493     0.4493     0.0e+00
  recent_holdout: recall              0.6446     0.6446     0.0e+00
  recent_holdout: accuracy            0.7990     0.7990     0.0e+00
  recent_holdout: roc_auc             0.8191     0.8191     0.0e+00
  recent_holdout: pr_auc              0.5114     0.5114     0.0e+00
  recent_holdout: threshold           0.2635     0.2635    -5.1e-13
  blocked CV holiday_rows: f1         0.6009     0.6009     0.0e+00
  blocked CV holiday_rows: roc_auc    0.8107     0.8107     0.0e+00
  blocked CV holiday_rows: pr_auc     0.6277     0.6277     0.0e+00
  blocked CV all: f1                  0.5212     0.5212     0.0e+00
  blocked CV all: roc_auc             0.8133     0.8133     0.0e+00
  blocked CV all: pr_auc              0.5213     0.5213     0.0e+00
  fixed cut-off in the bundle         0.2974     0.2974     5.9e-15
  prediction batch: cut-off           0.2905     0.2905     2.6e-14
  prediction batch: flagged late       3,175      3,175     0.0e+00
  prediction batch: mean probability  0.2455     0.2455     2.3e-14
  prediction batch: expected F1       0.5809     0.5809     2.7e-14

  per-shipment late probability, local against Vertex AI: largest difference 2.38e-13, mean difference 3.34e-14
  decisions identical for 10,001 of 10,001 shipments (100.00%)
  [compare finished in 0 s]

Done in 15.0 min. Results are in out\local
```

The backtest and train stages print nothing while they fit; expect a quiet 10 and 5 minutes.

### 3.4 Stages

| Stage | What it does | Main outputs in `out/local/` |
|---|---|---|
| `prepare` | Joins the two training files one-to-one on `ShipmentID`, cleans them, fits the preprocessor, builds the features | `joined_train.parquet`, `clean_train.parquet`, `preprocessor.joblib`, `features_train.parquet` |
| `backtest` | Trains on the past only and scores the following block, twice: the 2025 holiday season and the last 54 days of history | `backtest/backtest_report.json`, `backtest/*_predictions.parquet` |
| `train` | Checks the quality gate (recent-holdout F1 of at least 0.45), fits the final model on the full history with blocked cross-validation, writes the inference bundle | `model/preprocessor.joblib`, `model/model.joblib`, `model/metadata.json`, `model/training_diagnostics.json`, `model/blocked_cv_predictions.parquet`, `model/delay_hours_coefficients.csv` |
| `predict` | Sends the prediction files through the same steps with the stored preprocessor and model (nothing is refitted) and writes the submission file | `late_delivery_predictions.csv`, `scored_with_probabilities.csv`, `predict_report.json` |
| `compare` | Puts the local numbers next to the Vertex AI run and compares the predictions shipment by shipment | `comparison_with_vertex_ai.json` |

Run single stages by naming them; each stage reads the outputs of the stages before it:

```bash
python run_local.py prepare backtest      # only the backtests
python run_local.py train predict         # after a backtest: final model and prediction file
python run_local.py predict --policy fixed   # use the stored cut-off (0.2974) instead of the batch rule
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--data DIR` | `data/raw` | Folder with the four CSV files |
| `--out DIR` | `out/local` | Folder for artifacts and results |
| `--jobs N` | `8` | CPU threads. 8 is the value the pipeline used; lower it on a small machine |
| `--policy` | `expected_f1` | Decision rule for the prediction batch: `expected_f1` (cut-off chosen for the batch) or `fixed` (the cut-off stored in the bundle) |

Useful files after a run:

- `out/local/late_delivery_predictions.csv`: the two-column file for Gradescope (`ShipmentID`, `LateDeliveryPrediction`).
- `out/local/model/training_diagnostics.json`: the threshold experiments (precision, recall and F1 for cut-offs from 0.05 to 0.70, for all shipments and for holiday-period shipments) and the calibration table.
- `out/local/backtest/backtest_report.json`: every backtest metric, including the three member models separately.
- `out/local/model/delay_hours_coefficients.csv`: the effect of each driver on transit time, in hours.

## 4. How the workflow maps to the code

Every step is a plain function of file paths in `src/groundlink/steps.py`. `run_local.py` calls them directly; `pipelines/components.py` wraps the same calls as Vertex AI pipeline components.

Training:

| # | Pipeline step | Function | What happens |
|---|---|---|---|
| 1 | Integrate data | `steps.integrate_data` | One-to-one join of Shipment Summary and Dispatch Conditions on `ShipmentID`, with validation counts |
| 2 | Clean and validate | `steps.clean_and_validate` | Standardises category labels and timestamps; checks unique IDs, promise = dispatch + planned hours, the planned-hours formula, and label = (actual delivery later than promise) |
| 3 | Fit preprocessor | `steps.fit_preprocessor` | Fitted once on training data: category levels, imputation values, and the daily history of every dispatch-condition snapshot |
| 4 | Engineer features | `steps.engineer_features` | Applies the preprocessor: rebuilds missing snapshots, adds the derived features. 38 model columns: 22 original fields and 16 derived ones |
| 5 | Backtest and evaluate | `steps.backtest` | Chronological backtests with the decision rule used at inference |
| - | Quality gate | `holdout-f1-gate` | Continues only if the recent-holdout F1 is at least 0.45 |
| 6 | Train final model | `steps.train_final` | Fits the three members and the stacking layer on the full history; writes the bundle |
| 7 | Register model | cloud only | Uploads the bundle to Vertex AI Model Registry |
| 8 | Deploy endpoint and smoke test | cloud only | Deploys the model to an online endpoint and sends five real records through it |

The team-set 0.45 F1 gate is above the holdout baselines (0.30 for flagging all shipments; 0.40 at a 0.5 cutoff) and 7 standard deviations below the model’s holdout F1 of 0.53. It stops runs below 0.45; it does not rank models.

Batch inference: load the registered model (locally: read `out/local/model`), then `integrate_data`, `clean_and_validate`, `engineer_features` with the stored preprocessor, `steps.batch_predict`, `steps.export_predictions`.

The model (`src/groundlink/predictor.py`, `model.py`):

- **Delay-hours member.** Planned transit hours follow an exact formula of distance, transfers, destination type and service level. The member predicts actual transit hours with an additive regression (weighted ridge) and converts the gap between predicted and planned hours into a late probability with a Normal + Gamma noise model.
- **Logistic member.** L2 logistic regression on one-hot categories and standardised numeric fields.
- **Boosted member.** LightGBM with 1,500 shallow trees (8 leaves, learning rate 0.03).
- **Stacking layer.** The three members are fitted out-of-fold over six folds of 14-day time blocks. A logistic regression on their logits, with terms for planned-hours bands, blends and calibrates them.
- **Decision rule.** Probabilities are calibrated, so the cut-off that maximises expected F1 can be computed without labels (`evaluate.expected_f1_threshold`). A batch gets its own cut-off; single records use the fixed cut-off stored in the bundle.

Leakage control: `ActualDeliveryDateTime` and `LateDelivery` never enter the features. Actual transit hours are used only as the regression target of the delay-hours member.

## 5. Run on Google Cloud

The defaults in `pipelines/gcp_config.py` point to the project in which the reported runs were executed. They only work for accounts with access to that project. To run the pipelines in **your own project**, follow the steps below. Commands are for bash (Cloud Shell, macOS, Linux, Git Bash); in PowerShell set variables with `$env:GL_PROJECT = "..."`.

### 5.1 Prerequisites

- A Google Cloud project with billing enabled, and the `gcloud` CLI signed in (`gcloud auth login`).
- Python 3.12 or 3.13 with `pip install -r requirements-gcp.txt`.

### 5.2 Settings

```bash
export GL_PROJECT=your-project-id
export GL_PROJECT_NUMBER=$(gcloud projects describe $GL_PROJECT --format='value(projectNumber)')
export GL_REGION=us-central1
export GL_BUCKET=gs://ise543-groundlink-$GL_PROJECT_NUMBER
export GL_IMAGE=$GL_REGION-docker.pkg.dev/$GL_PROJECT/groundlink/late-delivery:1.0.0
```

`pipelines/gcp_config.py` reads these variables. The pipelines run as the Compute Engine default service account, `$GL_PROJECT_NUMBER-compute@developer.gserviceaccount.com`; set `GL_SERVICE_ACCOUNT` to use another one.

### 5.3 One-time setup

```bash
# APIs
gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
    storage.googleapis.com compute.googleapis.com --project $GL_PROJECT

# bucket and data
gcloud storage buckets create $GL_BUCKET --project $GL_PROJECT --location $GL_REGION --uniform-bucket-level-access
gcloud storage cp data/raw/*.csv $GL_BUCKET/data/raw/

# container image: one image for every pipeline step and for the endpoint
gcloud artifacts repositories create groundlink --repository-format=docker --location=$GL_REGION --project $GL_PROJECT
python docker/make_context.py
gcloud builds submit docker/context --tag $GL_IMAGE --project $GL_PROJECT
```

Service account roles. Skip this if the default service account of your project already has the Editor role:

```bash
SA=$GL_PROJECT_NUMBER-compute@developer.gserviceaccount.com
for ROLE in roles/aiplatform.user roles/storage.objectAdmin roles/artifactregistry.writer roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding $GL_PROJECT --member=serviceAccount:$SA --role=$ROLE --condition=None
done
```

Your own account needs the Vertex AI User role and the Service Account User role on that service account.

### 5.4 Submit the pipelines

```bash
gcloud auth application-default login
cd pipelines
python pipelines.py train        # training pipeline: steps 1 to 8 of section 4
python pipelines.py infer        # batch inference, after the training run has succeeded
```

Each command compiles both pipeline specifications (`training_pipeline.json`, `inference_pipeline.json`), submits one run and prints the link to the run in the console. Add `--no-cache` to force every step to run again. `python pipelines.py compile` only writes the specifications.

Follow a run in the console (Vertex AI > Pipelines) or with `python status.py <pipeline job id> [--errors]`.

In the reported runs the training pipeline took 55 minutes end to end, 22 of them for deploying the endpoint, and the inference pipeline took 8 minutes.

### 5.5 Results

- Predictions: `$GL_BUCKET/predictions/late_delivery_predictions.csv`. Download with `gcloud storage cp $GL_BUCKET/predictions/late_delivery_predictions.csv .`
- Model: Vertex AI > Model Registry > `groundlink-late-delivery`. The artifact folder holds `preprocessor.joblib`, `model.joblib` and `metadata.json`.
- Metrics and reports: open a step in the pipeline graph; the Metrics and Markdown artifacts hold the evaluation tables.
- Endpoint: Vertex AI > Online prediction > `groundlink-late-delivery-endpoint`.

Online prediction from Python:

```python
import json, os
import pandas as pd
from google.cloud import aiplatform

aiplatform.init(project=os.environ["GL_PROJECT"], location=os.environ["GL_REGION"])
endpoint = aiplatform.Endpoint.list(filter='display_name="groundlink-late-delivery-endpoint"')[0]
df = pd.read_csv("data/raw/shipment_summary_predict.csv").merge(pd.read_csv("data/raw/dispatch_conditions_predict.csv"), on="ShipmentID")
instances = json.loads(df.head(3).to_json(orient="records"))
print(endpoint.predict(instances=instances).predictions)
```

Each instance is one joined record (shipment fields plus dispatch-condition fields). The response holds `late_probability`, `LateDeliveryPrediction`, `expected_transit_hours` and the cut-off used.

### 5.6 Cost and clean-up

Pipeline steps bill only while they run. **The endpoint bills for as long as a model is deployed** (one n1-standard-2 node, about $0.11 per hour, $2.60 per day). Remove it when you are done:

```bash
gcloud ai endpoints list --region=$GL_REGION --project=$GL_PROJECT
gcloud ai endpoints describe ENDPOINT_ID --region=$GL_REGION --project=$GL_PROJECT --format='value(deployedModels.id)'
gcloud ai endpoints undeploy-model ENDPOINT_ID --deployed-model-id=DEPLOYED_MODEL_ID --region=$GL_REGION --project=$GL_PROJECT
gcloud ai endpoints delete ENDPOINT_ID --region=$GL_REGION --project=$GL_PROJECT
```

## 6. Serve the model locally

The endpoint container is a small FastAPI server. It can serve the bundle from a local run:

```bash
pip install fastapi "uvicorn[standard]"
MODEL_DIR=out/local/model python -m uvicorn groundlink.serve:app --app-dir src --port 8080
```

PowerShell: `$env:MODEL_DIR = "out/local/model"; python -m uvicorn groundlink.serve:app --app-dir src --port 8080`

Then, from a second terminal in the repository folder:

```python
import json, urllib.request
import pandas as pd

df = pd.read_csv("data/raw/shipment_summary_predict.csv").merge(pd.read_csv("data/raw/dispatch_conditions_predict.csv"), on="ShipmentID")
body = json.dumps({"instances": json.loads(df.head(3).to_json(orient="records"))}).encode()
request = urllib.request.Request("http://127.0.0.1:8080/predict", data=body, headers={"Content-Type": "application/json"})
print(json.loads(urllib.request.urlopen(request).read()))
```

These are the three shipments of the endpoint demonstration in the report, and the server returns the same probabilities: 0.121234, 0.202938 and 0.032929. Decisions use the fixed cut-off of the bundle (0.2974).

Online and batch probabilities agree as follows:

- A shipment with complete dispatch conditions gets exactly the batch probability (85% of the prediction records).
- A shipment with a missing dispatch condition is different when it is sent alone. The batch path rebuilds the missing value from the surrounding days of the same batch; a single request only has the stored training history. In 1,000 single-record requests the median difference for such records was 0.0004, and 3 decisions changed.
- Sending the whole batch in one request reproduces the batch file exactly.

## 7. EDA, experiments and notebooks

These scripts produced the analysis in the report. They were run on the Vertex AI Workbench instance (Linux, 16 vCPUs). Paths are relative to the repository, so they run anywhere; `GL_ROOT` points them to another folder.

```bash
pip install -r requirements-extra.txt
```

| Script | Purpose |
|---|---|
| `src/eda/eda.py` | All EDA figures and `eda_tables.json`, written to `out/eda/` (set `GL_EDA_OUT` to write elsewhere) |
| `src/exp/make_features.py` | Builds the feature matrix once and caches it in `out/cache/` for the experiment scripts |
| `src/exp/zoo.py <config> [threads]` | One model configuration through both validation schemes: `logreg_raw`, `rf`, `xgb`, `xgb_d3`, `cat`, `lgb_raw`, `lgb_core`, `lgb`, `lgb_small`, `lgb_linear`, `lgb_balanced`, `lgb_spw2`, `under`, `lgb_reg_ratio` |
| `src/exp/ablate.py`, `history.py` | Feature-family ablation; historical delivery-performance features |
| `src/exp/dist1.py` to `dist8.py` | Development of the delay-hours model: mean model, residual structure, noise model |
| `src/exp/dist9.py` | Stacking and calibration of the member models |
| `src/exp/diag_hol.py`, `diag_noise.py`, `calib_check.py`, `id_check.py`, `verify_claims.py` | Diagnostics and checks of the numbers quoted in the report |
| `src/exp/report_figs.py` | Experiment tables and figures in `out/model_figs/` |
| `src/exp/log_experiments.py` | Logs the experiments to Vertex AI Experiments |
| `notebooks/make_notebooks.py` | Builds and executes the two notebooks |
| `probe/probe1.py` to `probe4.py` | First look at the data: structure, the planned-hours formula, missing snapshots |

Run `make_features.py` first; the experiment scripts read its cache. `out/eda/` and `out/model_figs/` in this repository hold the outputs of the original runs.

## 8. Reproducibility

- Library versions are pinned and identical in `requirements.txt` and in the pipeline image (`docker/requirements.txt`).
- Nothing is random between runs: seeds are fixed, and the validation folds are fixed time blocks.
- `src/groundlink` in this repository is byte-identical to the package inside the image that produced the reported runs.
- Local run against the Vertex AI run, on Windows 11 with Python 3.13.2: every metric agrees to all printed digits, the 10,001 late probabilities differ by at most 2.4e-13, and all 10,001 decisions are identical. `python run_local.py compare` prints this comparison for your machine.
- The verified run used the default `--jobs 8`, the setting of the pipeline. `--jobs` also sets the thread count of the final boosted member.
- Verified locally: `run_local.py` (all stages), `pipelines.py compile` with default and with overridden settings, the local prediction server, and `src/exp/make_features.py`. The pipelines themselves ran on Vertex AI on 3 December 2026 from this code; the other experiment scripts ran on the Workbench instance.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `No matching distribution found for numpy==2.5.5` | The Python version is older than 3.12. Create the environment with Python 3.12 or 3.13 |
| PowerShell: "running scripts is disabled on this system" | Skip activation and call `.venv\Scripts\python.exe` directly |
| macOS: `Library not loaded: libomp.dylib` when importing LightGBM | `brew install libomp` |
| Windows: `DLL load failed ... The filename or extension is too long` | The repository sits in a very deep folder. Clone it to a short path such as `C:\work\ise543` |
| `missing out/local/...: run python run_local.py <stage> first` | Run the named stage; stages build on each other |
| Pipeline submission: permission denied on the service account | Grant your account the Service Account User role on the pipeline service account (section 5.3) |
| Pipeline step cannot pull the image | Build the image in the same project and region (section 5.3) and check `GL_IMAGE` |
