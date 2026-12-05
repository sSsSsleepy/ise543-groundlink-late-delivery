"""Record every model experiment in Vertex AI Experiments (parameters + validation metrics)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))).replace("\\", "/").rstrip("/") + "/"
import re
import pandas as pd
from google.cloud import aiplatform

E = pd.read_csv(ROOT + "out/model_figs/experiments.csv")
PARAMS = {
    "logreg_raw": dict(algorithm="LogisticRegression", C=0.5, features="raw fields, one-hot", imbalance="none"),
    "rf": dict(algorithm="RandomForest", n_estimators=300, min_samples_leaf=15, max_features=0.3, features="raw+engineered+lags", imbalance="none"),
    "xgb": dict(algorithm="XGBoost", max_depth=5, n_estimators=800, learning_rate=0.03, features="raw+engineered+lags", imbalance="none"),
    "xgb_d3": dict(algorithm="XGBoost", max_depth=3, n_estimators=1500, learning_rate=0.03, features="raw+engineered+lags", imbalance="none"),
    "cat": dict(algorithm="CatBoost", depth=6, iterations=800, learning_rate=0.08, features="raw+engineered+lags", imbalance="none"),
    "lgb_raw": dict(algorithm="LightGBM", num_leaves=24, n_estimators=700, learning_rate=0.03, features="raw fields", imbalance="none"),
    "lgb_core": dict(algorithm="LightGBM", num_leaves=24, n_estimators=700, learning_rate=0.03, features="raw+engineered", imbalance="none"),
    "lgb": dict(algorithm="LightGBM", num_leaves=24, n_estimators=700, learning_rate=0.03, features="raw+engineered+lags", imbalance="none"),
    "lgb_small": dict(algorithm="LightGBM", num_leaves=8, n_estimators=1500, learning_rate=0.03, features="raw+engineered+lags", imbalance="none"),
    "lgb_linear": dict(algorithm="LightGBM linear_tree", num_leaves=8, n_estimators=600, learning_rate=0.03, features="raw+engineered+lags", imbalance="none"),
    "lgb_balanced": dict(algorithm="LightGBM", num_leaves=24, n_estimators=700, learning_rate=0.03, features="raw+engineered+lags", imbalance="class_weight=balanced"),
    "lgb_spw2": dict(algorithm="LightGBM", num_leaves=24, n_estimators=700, learning_rate=0.03, features="raw+engineered+lags", imbalance="scale_pos_weight=2"),
    "under": dict(algorithm="LightGBM", num_leaves=24, n_estimators=500, learning_rate=0.03, features="raw+engineered+lags", imbalance="1:1 undersampling, 5 bags"),
    "lgb_reg_ratio": dict(algorithm="LightGBM regression", target="actual/planned ratio", num_leaves=24, n_estimators=700, features="raw+engineered+lags", imbalance="none"),
    "p_delay_hours": dict(algorithm="Delay-hours model", stage1="weighted ridge on actual transit hours", stage2="Normal+Gamma noise", features="raw+engineered", imbalance="none"),
    "p": dict(algorithm="Stacked ensemble", members="delay-hours + logistic + LightGBM(8 leaves)", stacker="logistic regression on member logits", features="raw+engineered", imbalance="none"),
}
import sys
sys.path.insert(0, ROOT + "pipelines")
from gcp_config import EXPERIMENT_NAME, PROJECT, REGION  # noqa: E402

aiplatform.init(project=PROJECT, location=REGION, experiment=EXPERIMENT_NAME)
for _, r in E.iterrows():
    name = re.sub(r"[^a-z0-9-]", "-", ("exp-" + r["key"].replace("p_delay_hours", "delay-hours-model").replace("_", "-")).lower()).replace("exp-p", "exp-stacked-ensemble") if r["key"] == "p" else re.sub(r"[^a-z0-9-]", "-", ("exp-" + r["key"].replace("p_delay_hours", "delay-hours-model").replace("_", "-")).lower())
    try:
        aiplatform.start_run(name)
    except Exception:
        aiplatform.start_run(name, resume=True)
    aiplatform.log_params({**{k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in PARAMS.get(r["key"], {}).items()}, "family": r["family"], "validation": "leave-time-blocks-out (6 folds) + holiday-2025 backtest"})
    mets = {k: float(r[k]) for k in ["cv_roc_auc", "cv_pr_auc", "cv_f1_best", "cv_precision_best", "cv_recall_best", "cvhol_roc_auc", "cvhol_pr_auc", "cvhol_f1_best", "cvhol_precision_best", "cvhol_recall_best", "bt_roc_auc", "bt_pr_auc", "bt_f1_best"] if pd.notna(r[k])}
    for k in ("cv_f1_at_0_5", "cv_logloss", "cvhol_f1_at_0_5"):
        if k in r and pd.notna(r[k]):
            mets[k] = float(r[k])
    aiplatform.log_metrics(mets)
    aiplatform.end_run()
    print("logged", name)
print(aiplatform.get_experiment_df().shape)
