"""Late-delivery predictor: three member models, a cross-fitted stacking layer, and the decision rule.

Members   delay-hours model (regression + noise model), logistic regression, shallow boosted trees.
Stacking  member probabilities are produced out-of-fold over leave-out time blocks; a small logistic
          regression on their logits (with planned-hours band terms) learns the blend and calibrates it.
Decision  fixed cut-off for single records; expected-F1 cut-off for a scored batch.

The bundle written by the training pipeline is the single source of truth for inference:
    preprocessor.joblib   categories, imputation tables, snapshot history (fitted on training data)
    model.joblib          fitted predictor (plain arrays + a LightGBM model string)
    metadata.json         feature list, thresholds, validation metrics, library versions
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd

from . import prep
from .evaluate import expected_f1_threshold, week_blocks
from .model import DelayHoursModel

FEATURE_GROUPS = ("core",)
ID_COLS = ["ShipmentID", "ScheduledDispatchDateTime"]
LABEL_COLS = ["LateDelivery", "actual_h"]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------------------------------
# blend members
# ----------------------------------------------------------------------------------------------
class LogisticMember:
    """L2 logistic regression on one-hot categoricals + standardised numerics (stored as arrays)."""

    def __init__(self, categories: dict, C: float = 0.5):
        self.categories = {k: list(v) for k, v in categories.items()}
        self.C = C

    def _design(self, X):
        cols = {}
        for c, levels in self.categories.items():
            v = X[c].astype(object).to_numpy()
            for lev in levels:
                cols[f"{c}={lev}"] = (v == lev).astype(float)
        for c in self.numeric:
            cols[c] = X[c].to_numpy(dtype=float)
        return pd.DataFrame(cols, index=X.index)

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression

        self.numeric = [c for c in X.columns if c not in self.categories]
        D = self._design(X)
        self.columns = list(D.columns)
        self.fill = D.median().to_numpy(dtype=float)
        A = np.where(np.isnan(D.to_numpy(dtype=float)), self.fill, D.to_numpy(dtype=float))
        self.center, self.scale = A.mean(0), np.where(A.std(0) == 0, 1.0, A.std(0))
        m = LogisticRegression(C=self.C, max_iter=2000).fit((A - self.center) / self.scale, np.asarray(y, dtype=int))
        self.coef, self.intercept = m.coef_[0].astype(float), float(m.intercept_[0])
        return self

    def predict_proba(self, X):
        A = self._design(X)[self.columns].to_numpy(dtype=float)
        A = np.where(np.isnan(A), self.fill, A)
        return _sigmoid(((A - self.center) / self.scale) @ self.coef + self.intercept)


class BoostedMember:
    """Shallow gradient-boosted trees (LightGBM); kept as a model string so the bundle stays portable."""

    PARAMS = dict(n_estimators=1500, learning_rate=0.03, num_leaves=8, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, cat_smooth=20, verbose=-1)

    def __init__(self, params: dict | None = None, n_jobs: int = 8):
        self.params = dict(self.PARAMS, **(params or {}))
        self.n_jobs = n_jobs

    def fit(self, X, y):
        import lightgbm as lgb

        self.features = list(X.columns)
        self.cat_levels = {c: list(X[c].cat.categories) for c in X.columns if str(X[c].dtype) == "category"}
        m = lgb.LGBMClassifier(**self.params, n_jobs=self.n_jobs).fit(X, np.asarray(y, dtype=int))
        self.model_str = m.booster_.model_to_string()
        self._booster = None
        return self

    def predict_proba(self, X):
        import lightgbm as lgb

        if getattr(self, "_booster", None) is None:
            self._booster = lgb.Booster(model_str=self.model_str)
        A = X[self.features].copy()
        for c, lev in self.cat_levels.items():
            A[c] = pd.Categorical(A[c].astype(object), categories=lev)
        return self._booster.predict(A)

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_booster"] = None
        return s


# ----------------------------------------------------------------------------------------------
# predictor
# ----------------------------------------------------------------------------------------------
MEMBERS = ("delay_hours", "logistic", "boosted")
RAW_FEATURES = prep.CAT_COLS + prep.NUM_SHIP + prep.NUM_COND + ["dispatch_hour", "dispatch_dow"]
BAND_EDGES = (30.0, 54.0, 84.0)      # planned-hours bands used by the stacking layer


def _fit_members(F: pd.DataFrame, categories: dict, features: list[str], n_jobs: int = 2) -> dict:
    X = F[features]
    y = F["LateDelivery"].to_numpy(dtype=int)
    return {"delay_hours": DelayHoursModel(categories).fit(X, F["actual_h"].to_numpy(dtype=float), y),
            "logistic": LogisticMember({c: categories[c] for c in prep.CAT_COLS}).fit(X[RAW_FEATURES], y),
            "boosted": BoostedMember(n_jobs=n_jobs).fit(X, y)}


def _member_proba(members: dict, F: pd.DataFrame, features: list[str]) -> dict:
    X = F[features]
    return {"delay_hours": members["delay_hours"].predict_proba(X), "logistic": members["logistic"].predict_proba(X[RAW_FEATURES]), "boosted": members["boosted"].predict_proba(X)}


def _fold(F_tr, F_va, categories, features):
    return _member_proba(_fit_members(F_tr, categories, features, n_jobs=2), F_va, features)


def _stack_design(member_p: dict, planned) -> np.ndarray:
    L = np.column_stack([_logit(member_p[k]) for k in MEMBERS])
    band = np.eye(len(BAND_EDGES) + 1)[np.digitize(np.asarray(planned, dtype=float), BAND_EDGES)][:, 1:]
    return np.column_stack([L, band, L[:, [0]] * band])


class LateDeliveryPredictor:
    def __init__(self, categories: dict, n_jobs: int = 8, n_blocks: int = 6):
        self.categories = categories
        self.n_jobs = n_jobs
        self.n_blocks = n_blocks
        self.threshold = 0.5

    @staticmethod
    def model_columns(F: pd.DataFrame) -> list[str]:
        return [c for c in F.columns if c not in ID_COLS + LABEL_COLS]

    def fit(self, F: pd.DataFrame):
        """`F` = engineered features plus LateDelivery and actual_h."""
        from joblib import Parallel, delayed
        from sklearn.linear_model import LogisticRegression

        F = F.reset_index(drop=True)
        self.features = self.model_columns(F)
        y = F["LateDelivery"].to_numpy(dtype=int)
        planned = F["PlannedTransitHours"].to_numpy(dtype=float)
        folds = [(tr, va) for _, tr, va in week_blocks(F["ScheduledDispatchDateTime"], k=self.n_blocks)]
        res = Parallel(n_jobs=min(self.n_blocks, max(1, self.n_jobs // 2)))(delayed(_fold)(F[tr], F[va], self.categories, self.features) for tr, va in folds)
        oof = {k: np.empty(len(F)) for k in MEMBERS}
        for (tr, va), r in zip(folds, res):
            for k in MEMBERS:
                oof[k][va] = r[k]
        A = _stack_design(oof, planned)
        stack = LogisticRegression(C=10.0, max_iter=1000).fit(A, y)
        self.stack_coef, self.stack_intercept = stack.coef_[0].astype(float), float(stack.intercept_[0])
        # cross-fitted stacked probabilities: honest estimate of the full model on every historical shipment
        cv = np.empty(len(F))
        for tr, va in folds:
            m = LogisticRegression(C=10.0, max_iter=1000).fit(A[tr], y[tr])
            cv[va] = m.predict_proba(A[va])[:, 1]
        self.oof_members_ = oof
        self.oof_ = cv
        hol = (F["HolidayDemandPeriod"] == 1).to_numpy()
        # fixed cut-off for single records: expected-F1 rule on the cross-fitted probabilities of the congested (holiday) regime
        self.threshold = float(expected_f1_threshold(cv[hol] if hol.sum() > 2000 else cv)[0])
        self.members = _fit_members(F, self.categories, self.features, n_jobs=self.n_jobs)
        return self

    def member_proba(self, F: pd.DataFrame) -> dict:
        return _member_proba(self.members, F, self.features)

    def predict_proba(self, F: pd.DataFrame) -> np.ndarray:
        A = _stack_design(self.member_proba(F), F["PlannedTransitHours"].to_numpy(dtype=float))
        return _sigmoid(A @ self.stack_coef + self.stack_intercept)

    def predict_hours(self, F: pd.DataFrame) -> np.ndarray:
        return self.members["delay_hours"].predict_hours(F[self.features])

    def stack_weights(self) -> dict:
        return {**{k: float(w) for k, w in zip(MEMBERS, self.stack_coef[:3])}, "intercept": self.stack_intercept,
                "band_offsets": [float(v) for v in self.stack_coef[3:6]], "delay_hours_slope_by_band": [float(v) for v in self.stack_coef[6:9]]}

    def decide(self, p: np.ndarray, policy: str = "fixed") -> tuple[np.ndarray, float]:
        """`fixed`: stored cut-off.  `expected_f1`: the cut-off that maximises expected F1 for this batch."""
        thr = expected_f1_threshold(p)[0] if policy == "expected_f1" else self.threshold
        return (np.asarray(p) >= thr).astype(int), float(thr)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("oof_", "oof_members_")}


# ----------------------------------------------------------------------------------------------
# bundle I/O and end-to-end scoring
# ----------------------------------------------------------------------------------------------
def make_features(clean: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Engineered features with identifiers (and labels when present). Never refits anything."""
    X = prep.build_features(clean, art, groups=FEATURE_GROUPS)
    F = pd.concat([clean[ID_COLS].reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    if "LateDelivery" in clean.columns:
        F["LateDelivery"] = clean["LateDelivery"].to_numpy()
        F["actual_h"] = clean["actual_h"].to_numpy()
    return F


def save_bundle(directory: str, art: dict, predictor: LateDeliveryPredictor, metadata: dict):
    os.makedirs(directory, exist_ok=True)
    joblib.dump(art, os.path.join(directory, "preprocessor.joblib"), compress=3)
    joblib.dump(predictor, os.path.join(directory, "model.joblib"), compress=3)
    with open(os.path.join(directory, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=str)


def load_bundle(directory: str) -> dict:
    return {"art": joblib.load(os.path.join(directory, "preprocessor.joblib")), "predictor": joblib.load(os.path.join(directory, "model.joblib")),
            "metadata": json.load(open(os.path.join(directory, "metadata.json")))}


def score_records(bundle: dict, records: pd.DataFrame, policy: str = "fixed") -> pd.DataFrame:
    """Raw joined records -> probability and decision, applying the stored preprocessing."""
    clean = prep.clean_records(records)
    F = make_features(clean, bundle["art"])
    pred = bundle["predictor"]
    p = pred.predict_proba(F)
    yhat, thr = pred.decide(p, policy)
    return pd.DataFrame({"ShipmentID": F["ShipmentID"].to_numpy(), "late_probability": p, "expected_transit_hours": pred.predict_hours(F),
                         "LateDeliveryPrediction": yhat, "threshold": thr})
