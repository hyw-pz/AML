"""
shap_explainer.py
-----------------
Generates SHAP-based explanations for triage model decisions.

For each escalated alert, produces:
  - A human-readable reason summary (top contributing features)
  - A waterfall plot (individual alert explanation)

Batch outputs:
  - SHAP summary plot (feature importance across all alerts)
  - Beeswarm plot
  - alert_explanations.csv (top-3 reasons per alert)

This is the explainability layer that mirrors Hawk's core product
differentiator: every flagged alert comes with a reasoning trace.
"""

import os
import logging
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

logger = logging.getLogger(__name__)


# ── Feature name cleanup ──────────────────────────────────────────────────────

FEATURE_LABELS = {
    "tx_count_1h":              "Transactions in last 1 hour",
    "tx_count_24h":             "Transactions in last 24 hours",
    "tx_count_7d":              "Transactions in last 7 days",
    "tx_amount_sum_24h":        "Total amount sent (24h)",
    "tx_amount_mean_24h":       "Average transaction size (24h)",
    "tx_amount_max_24h":        "Largest single transaction (24h)",
    "structuring_score_24h":    "Structuring pattern score (24h)",
    "round_amount_frac_24h":    "Fraction of round-number amounts",
    "unique_counterparties_24h":"Unique counterparties (24h)",
    "in_degree":                "Accounts sending to this account",
    "out_degree":               "Accounts receiving from this account",
    "degree_ratio":             "Out/total degree ratio",
    "clustering_coeff":         "Network clustering coefficient",
    "pagerank":                 "Network centrality (PageRank)",
    "hits_hub":                 "Hub score (distributes to many)",
    "hits_authority":           "Authority score (receives from many)",
    "dist_to_fraudster":        "Network distance to known fraudster",
    "rule_score":               "Rule engine severity score",
    "is_off_hours":             "Activity during off-hours",
    "is_weekend":               "Weekend activity",
}


def _label(feature_name: str) -> str:
    return FEATURE_LABELS.get(feature_name, feature_name.replace("_", " ").title())


# ── Core explainer ────────────────────────────────────────────────────────────

def build_explainer(model, X: pd.DataFrame) -> shap.Explainer:
    """
    Create a SHAP TreeExplainer for XGBoost / LightGBM.
    Falls back to KernelExplainer for unsupported model types.
    """
    try:
        explainer = shap.TreeExplainer(model)
        logger.info("Using TreeExplainer.")
    except Exception:
        logger.warning("TreeExplainer unavailable; using KernelExplainer (slower).")
        background = shap.sample(X, min(100, len(X)))
        explainer  = shap.KernelExplainer(model.predict_proba, background)
    return explainer


def compute_shap_values(
    explainer: shap.Explainer,
    X: pd.DataFrame,
) -> np.ndarray:
    """Return SHAP values array (shape: n_samples × n_features)."""
    shap_vals = explainer(X)
    # For binary classifiers, take positive class
    if hasattr(shap_vals, "values"):
        vals = shap_vals.values
        if vals.ndim == 3:
            vals = vals[:, :, 1]
    else:
        vals = np.array(shap_vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
    logger.info("SHAP values computed: shape %s", vals.shape)
    return vals


# ── Per-alert explanation ─────────────────────────────────────────────────────

def alert_reason_summary(
    shap_row: np.ndarray,
    feature_names: list,
    risk_score: float,
    top_n: int = 3,
) -> dict:
    """
    For a single alert, return the top N positive/negative SHAP contributors
    as a human-readable dict.

    Example output:
    {
      "risk_score": 0.87,
      "top_reasons": [
        {"feature": "Transactions in last 1 hour", "shap": 0.34, "direction": "↑ Risk"},
        {"feature": "Structuring pattern score",   "shap": 0.28, "direction": "↑ Risk"},
        {"feature": "Average transaction size",    "shap": -0.06,"direction": "↓ Risk"},
      ]
    }
    """
    pairs = sorted(
        zip(shap_row, feature_names),
        key=lambda x: abs(x[0]),
        reverse=True,
    )[:top_n]

    reasons = [
        {
            "feature":   _label(feat),
            "shap":      round(float(val), 4),
            "direction": "↑ Risk" if val > 0 else "↓ Risk",
        }
        for val, feat in pairs
    ]
    return {"risk_score": round(risk_score, 4), "top_reasons": reasons}


def format_analyst_report(summary: dict, account_id: str, alert_type: str) -> str:
    """
    Render a triage explanation as a text block for an analyst.
    """
    lines = [
        f"Alert — Account: {account_id}  |  Type: {alert_type}  |  Risk Score: {summary['risk_score']:.2f}",
        "─" * 60,
        "Top contributing factors:",
    ]
    for i, r in enumerate(summary["top_reasons"], 1):
        lines.append(f"  {i}. {r['feature']:<45}  {r['direction']}  (SHAP: {r['shap']:+.3f})")
    lines.append("─" * 60)
    return "\n".join(lines)


# ── Batch plots ───────────────────────────────────────────────────────────────

def plot_summary(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    output_dir: str = "outputs",
    max_display: int = 20,
) -> None:
    """Global feature importance — beeswarm plot."""
    fig, ax = plt.subplots(figsize=(10, 8))
    renamed_X = X.rename(columns={c: _label(c) for c in X.columns})
    shap.summary_plot(
        shap_values,
        renamed_X,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title("SHAP Feature Importance — AML Triage Model", fontsize=13)
    plt.tight_layout()
    path = os.path.join(output_dir, "shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("SHAP summary plot saved to %s", path)


def plot_waterfall(
    explainer: shap.Explainer,
    X: pd.DataFrame,
    alert_idx: int,
    output_dir: str = "outputs",
    account_id: str = "unknown",
) -> None:
    """Single-alert waterfall plot."""
    shap_vals = explainer(X.iloc[[alert_idx]])
    if hasattr(shap_vals, "values") and shap_vals.values.ndim == 3:
        # Positive class
        import shap as _shap
        sv = _shap.Explanation(
            values=shap_vals.values[0, :, 1],
            base_values=shap_vals.base_values[0, 1],
            data=shap_vals.data[0],
            feature_names=[_label(c) for c in X.columns],
        )
    else:
        sv = shap_vals[0]
        sv.feature_names = [_label(c) for c in X.columns]

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(sv, show=False)
    plt.title(f"Alert Explanation — Account: {account_id}", fontsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, f"waterfall_{account_id}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Waterfall plot saved to %s", path)


# ── Batch explanation export ──────────────────────────────────────────────────

def export_explanations(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    scored_alerts: pd.DataFrame,
    output_dir: str = "outputs",
    top_n: int = 3,
) -> pd.DataFrame:
    """
    For every alert, generate a reason summary and save to CSV.
    Returns a DataFrame with columns:
        account_id, alert_type, risk_score,
        reason_1, reason_2, reason_3  (+ shap values)
    """
    feature_names = X.columns.tolist()
    records = []

    for i, (_, alert_row) in enumerate(scored_alerts.iterrows()):
        if i >= len(shap_values):
            break
        summary = alert_reason_summary(
            shap_values[i],
            feature_names,
            risk_score=alert_row.get("risk_score", 0.0),
            top_n=top_n,
        )
        rec = {
            "account_id":       alert_row.get("account_id", ""),
            "alert_timestamp":  alert_row.get("alert_timestamp", ""),
            "risk_score":       summary["risk_score"],
            "triage_decision":  alert_row.get("triage_decision", ""),
        }
        for j, reason in enumerate(summary["top_reasons"], 1):
            rec[f"reason_{j}"]      = reason["feature"]
            rec[f"reason_{j}_shap"] = reason["shap"]
            rec[f"reason_{j}_dir"]  = reason["direction"]
        records.append(rec)

    df = pd.DataFrame(records)
    out_path = os.path.join(output_dir, "alert_explanations.csv")
    df.to_csv(out_path, index=False)
    logger.info("Alert explanations saved to %s", out_path)
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import joblib

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    features_path = os.path.join("data", "processed", "features.csv")
    scored_path   = os.path.join("outputs", "scored_alerts.csv")
    model_path    = os.path.join("outputs", "xgboost_triage.joblib")

    for p in [features_path, scored_path, model_path]:
        if not os.path.exists(p):
            logger.error("Missing file: %s", p)
            sys.exit(1)

    features      = pd.read_csv(features_path)
    scored_alerts = pd.read_csv(scored_path)
    model         = joblib.load(model_path)

    ID_COLS    = ["account_id", "alert_timestamp", "supporting_tx_ids", "is_laundering"]
    X = features.drop(columns=[c for c in ID_COLS if c in features.columns]).fillna(0)
    for col in X.select_dtypes(include="object").columns:
        from sklearn.preprocessing import LabelEncoder
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    os.makedirs("outputs", exist_ok=True)

    explainer   = build_explainer(model, X)
    shap_values = compute_shap_values(explainer, X)

    # Global summary plot
    plot_summary(shap_values, X, output_dir="outputs")

    # Waterfall for top 3 highest-risk alerts
    top_alerts = scored_alerts.nlargest(3, "risk_score").reset_index(drop=True)
    for i, row in top_alerts.iterrows():
        idx = scored_alerts.index[scored_alerts["account_id"] == row["account_id"]].tolist()
        if idx:
            plot_waterfall(explainer, X, idx[0], output_dir="outputs",
                           account_id=row["account_id"])

    # Export all explanations
    export_explanations(shap_values, X, scored_alerts, output_dir="outputs")

    # Print sample analyst reports
    for i, row in top_alerts.iterrows():
        summary = alert_reason_summary(
            shap_values[i], X.columns.tolist(), risk_score=row["risk_score"]
        )
        print(format_analyst_report(summary, row["account_id"], alert_type="HIGH RISK"))
        print()
