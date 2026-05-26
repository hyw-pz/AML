"""
triage_model.py
---------------
ML triage model: scores each rule-generated alert with a risk probability.

Two models compared:
  - XGBoost  (strong baseline, interpretable feature importances)
  - LightGBM (faster training, good on imbalanced data)

Handles extreme class imbalance via:
  1. scale_pos_weight / class_weight in model
  2. Optional SMOTE oversampling
  3. Threshold tuning on Precision-Recall curve

Outputs:
  - Trained model (.joblib)
  - Alert-level risk scores
  - Evaluation report (PR-AUC, F1, confusion matrix)
"""

import os
import json
import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

logger = logging.getLogger(__name__)

# ── Config defaults ──────────────────────────────────────────────────────────

DEFAULT_XGB_PARAMS = {
    "n_estimators":     500,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "eval_metric":      "aucpr",
    "early_stopping_rounds": 30,
    "random_state":     42,
}

DEFAULT_LGB_PARAMS = {
    "n_estimators":   500,
    "max_depth":      6,
    "learning_rate":  0.05,
    "subsample":      0.8,
    "colsample_bytree": 0.8,
    "n_jobs":         -1,
    "random_state":   42,
}

ID_COLS    = ["account_id", "alert_timestamp", "supporting_tx_ids"]
TARGET_COL = "is_laundering"


# ── Data prep ─────────────────────────────────────────────────────────────────

def prepare_data(
    features: pd.DataFrame,
    use_smote: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Split feature matrix into X, y; optionally apply SMOTE.

    Returns: X_train, y_train, X_meta (ID columns kept for traceability)
    """
    meta = features[[c for c in ID_COLS if c in features.columns]].copy()
    y    = features[TARGET_COL].astype(int)
    X    = features.drop(columns=[c for c in ID_COLS + [TARGET_COL] if c in features.columns])

    # Encode any remaining categoricals
    for col in X.select_dtypes(include="object").columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X = X.fillna(0)

    imbalance_ratio = (y == 0).sum() / max((y == 1).sum(), 1)
    logger.info(
        "Class distribution — negative: %d  positive: %d  ratio: %.1f:1",
        (y == 0).sum(), (y == 1).sum(), imbalance_ratio,
    )

    if use_smote and (y == 1).sum() > 5:
        logger.info("Applying SMOTE oversampling...")
        sm = SMOTE(random_state=random_state, k_neighbors=min(5, (y == 1).sum() - 1))
        X, y = sm.fit_resample(X, y)
        logger.info("After SMOTE — negative: %d  positive: %d", (y == 0).sum(), (y == 1).sum())

    return X, y, meta


# ── Model training ────────────────────────────────────────────────────────────

def train_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    params: Optional[dict] = None,
) -> xgb.XGBClassifier:
    p = {**DEFAULT_XGB_PARAMS, **(params or {})}

    imbalance = (y == 0).sum() / max((y == 1).sum(), 1)
    p["scale_pos_weight"] = imbalance

    model = xgb.XGBClassifier(**p)
    X_tr, X_val = X.iloc[: int(len(X) * 0.85)], X.iloc[int(len(X) * 0.85) :]
    y_tr, y_val = y.iloc[: int(len(y) * 0.85)], y.iloc[int(len(y) * 0.85) :]

    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=50)
    logger.info("XGBoost trained.")
    return model


def train_lightgbm(
    X: pd.DataFrame,
    y: pd.Series,
    params: Optional[dict] = None,
) -> lgb.LGBMClassifier:
    p = {**DEFAULT_LGB_PARAMS, **(params or {})}

    imbalance = (y == 0).sum() / max((y == 1).sum(), 1)
    p["scale_pos_weight"] = imbalance

    model = lgb.LGBMClassifier(**p)
    model.fit(X, y)
    logger.info("LightGBM trained.")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str = "model",
    output_dir: str = "outputs",
    cv_folds: int = 5,
) -> dict:
    """
    Cross-validated evaluation focused on Precision-Recall.
    Saves PR curve and confusion matrix plots.
    """
    os.makedirs(output_dir, exist_ok=True)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    y_proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

    pr_auc  = average_precision_score(y, y_proba)
    roc_auc = roc_auc_score(y, y_proba)

    # Find optimal threshold: maximise F1
    precision_arr, recall_arr, thresholds = precision_recall_curve(y, y_proba)
    f1_scores = 2 * precision_arr * recall_arr / (precision_arr + recall_arr + 1e-9)
    best_idx  = np.argmax(f1_scores)
    best_thr  = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    y_pred = (y_proba >= best_thr).astype(int)
    f1     = f1_score(y, y_pred)
    cm     = confusion_matrix(y, y_pred)

    fp_rate_before = 1.0                        # rule-only baseline: all alerts reviewed
    fp_rate_after  = cm[0, 1] / max(cm[0].sum(), 1)  # FP / total actual negatives
    fp_reduction   = (1 - fp_rate_after / fp_rate_before) if fp_rate_before > 0 else 0

    results = {
        "model":            model_name,
        "pr_auc":           round(pr_auc, 4),
        "roc_auc":          round(roc_auc, 4),
        "f1":               round(f1, 4),
        "best_threshold":   round(float(best_thr), 4),
        "recall_at_threshold": round(float(recall_arr[best_idx]), 4),
        "precision_at_threshold": round(float(precision_arr[best_idx]), 4),
        "fp_reduction_pct": round(fp_reduction * 100, 1),
    }

    logger.info(
        "[%s] PR-AUC=%.3f  ROC-AUC=%.3f  F1=%.3f  FP-reduction=%.0f%%",
        model_name, pr_auc, roc_auc, f1, fp_reduction * 100,
    )
    logger.info("\n%s", classification_report(y, y_pred, target_names=["Legit", "Suspicious"]))

    # ── Plots ──────────────────────────────────────────────────────────────

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{model_name} — Triage Evaluation", fontsize=14)

    # PR Curve
    axes[0].plot(recall_arr, precision_arr, color="#e63946", lw=2,
                 label=f"PR-AUC = {pr_auc:.3f}")
    axes[0].scatter(recall_arr[best_idx], precision_arr[best_idx],
                    color="black", zorder=5, label=f"Best threshold = {best_thr:.2f}")
    axes[0].set_xlabel("Recall (True Positive Rate)")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Confusion Matrix
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
        xticklabels=["Predicted Legit", "Predicted Suspicious"],
        yticklabels=["Actual Legit", "Actual Suspicious"],
    )
    axes[1].set_title(f"Confusion Matrix (threshold={best_thr:.2f})")

    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"{model_name}_evaluation.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    logger.info("Evaluation plot saved to %s", plot_path)

    return results


def compare_models(results_list: list, output_dir: str = "outputs") -> pd.DataFrame:
    """Print a comparison table and save it."""
    df = pd.DataFrame(results_list)
    logger.info("\n%s", df.to_string(index=False))
    df.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)
    return df


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_alerts(
    model,
    X: pd.DataFrame,
    meta: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Apply trained triage model to new alerts.
    Returns meta + risk_score + triage_decision columns.
    """
    proba = model.predict_proba(X)[:, 1]
    scored = meta.copy().reset_index(drop=True)
    scored["risk_score"]      = proba
    scored["triage_decision"] = np.where(proba >= threshold, "ESCALATE", "SUPPRESS")
    return scored.sort_values("risk_score", ascending=False)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    features_path = os.path.join("data", "processed", "features.csv")
    if not os.path.exists(features_path):
        logger.error("features.csv not found. Run feature_engineering.py first.")
        sys.exit(1)

    features = pd.read_csv(features_path)

    X, y, meta = prepare_data(features, use_smote=True)

    all_results = []

    # XGBoost
    xgb_model = train_xgboost(X, y)
    xgb_res   = evaluate_model(xgb_model, X, y, model_name="XGBoost", output_dir="outputs")
    all_results.append(xgb_res)
    joblib.dump(xgb_model, os.path.join("outputs", "xgboost_triage.joblib"))

    # LightGBM
    lgb_model = train_lightgbm(X, y)
    lgb_res   = evaluate_model(lgb_model, X, y, model_name="LightGBM", output_dir="outputs")
    all_results.append(lgb_res)
    joblib.dump(lgb_model, os.path.join("outputs", "lightgbm_triage.joblib"))

    # Comparison
    compare_models(all_results, output_dir="outputs")

    # Score alerts using best model (choose by PR-AUC)
    best_model = xgb_model if xgb_res["pr_auc"] >= lgb_res["pr_auc"] else lgb_model
    best_thr   = xgb_res["best_threshold"] if xgb_res["pr_auc"] >= lgb_res["pr_auc"] else lgb_res["best_threshold"]

    scored = score_alerts(best_model, X, meta, threshold=best_thr)
    scored.to_csv(os.path.join("outputs", "scored_alerts.csv"), index=False)
    logger.info("Scored alerts saved.")
