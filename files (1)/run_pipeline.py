"""
run_pipeline.py
---------------
End-to-end AML triage pipeline entry point.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --config configs/config.yaml --smote --explain
"""

import argparse
import logging
import os
import sys
import yaml

import pandas as pd
import joblib

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rules.rule_engine          import run_all_rules
from src.features.feature_engineering import build_feature_matrix
from src.models.triage_model        import (
    prepare_data, train_xgboost, train_lightgbm,
    evaluate_model, compare_models, score_alerts,
)
from src.explainability.shap_explainer import (
    build_explainer, compute_shap_values,
    plot_summary, export_explanations,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_ibm_amlworld(data_dir: str) -> pd.DataFrame:
    """
    Load IBM AMLworld CSV(s) from data/raw/ and normalise column names.
    Supports both HI-Small and LI-Large variants.
    """
    candidates = [
        "HI-Small_Trans.csv",
        "LI-Small_Trans.csv",
        "HI-Large_Trans.csv",
        "LI-Large_Trans.csv",
    ]
    for fname in candidates:
        path = os.path.join(data_dir, fname)
        if os.path.exists(path):
            logger.info("Loading %s ...", path)
            df = pd.read_csv(path)
            # IBM AMLworld column names
            rename = {
                "Timestamp":           "timestamp",
                "From Bank":           "from_bank",
                "Account":             "account_id",
                "To Bank":             "to_bank",
                "Account.1":           "counterparty_id",
                "Amount Received":     "amount",
                "Receiving Currency":  "currency",
                "Payment Format":      "payment_format",
                "Is Laundering":       "is_laundering",
            }
            df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
            df["tx_id"]   = df.index.astype(str)
            df["tx_type"] = "debit"
            logger.info("Loaded %d transactions.", len(df))
            return df

    raise FileNotFoundError(
        f"No IBM AMLworld CSV found in {data_dir}. "
        "Download from: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
    )


def main():
    parser = argparse.ArgumentParser(description="AML Triage Pipeline")
    parser.add_argument("--config",  default="configs/config.yaml")
    parser.add_argument("--smote",   action="store_true", default=True)
    parser.add_argument("--explain", action="store_true", default=True)
    args = parser.parse_args()

    cfg       = load_config(args.config)
    data_dir  = cfg.get("data_dir",  os.path.join("data", "raw"))
    out_dir   = cfg.get("output_dir", "outputs")
    proc_dir  = os.path.join("data", "processed")

    os.makedirs(out_dir,  exist_ok=True)
    os.makedirs(proc_dir, exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 1 — Loading transaction data")
    logger.info("=" * 55)
    txns = load_ibm_amlworld(data_dir)

    # ── 2. Rule engine ────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 2 — Running AML rule engine")
    logger.info("=" * 55)
    alerts = run_all_rules(txns)
    if alerts.empty:
        logger.error("No alerts generated. Check transaction data format.")
        sys.exit(1)
    alerts.to_csv(os.path.join(proc_dir, "raw_alerts.csv"), index=False)

    # ── 3. Feature engineering ────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 3 — Building feature matrix")
    logger.info("=" * 55)

    # If ground truth is available in txns, propagate labels to alerts
    labels = None
    if "is_laundering" in txns.columns:
        # Map: alert is positive if any supporting tx is laundering
        tx_label = txns.set_index("tx_id")["is_laundering"].astype(int).to_dict()
        def alert_label(row):
            ids = str(row.get("supporting_tx_ids", "")).split(",")
            return int(any(tx_label.get(i.strip(), 0) for i in ids))
        labels = alerts.apply(alert_label, axis=1)

    features = build_feature_matrix(txns, alerts, labels=labels)
    features.to_csv(os.path.join(proc_dir, "features.csv"), index=False)

    if labels is None or features["is_laundering"].sum() == 0:
        logger.warning(
            "No ground truth labels found. Skipping model training. "
            "Ensure your dataset includes 'Is Laundering' column."
        )
        sys.exit(0)

    # ── 4. Model training ─────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 4 — Training triage models")
    logger.info("=" * 55)
    X, y, meta = prepare_data(features, use_smote=args.smote)

    all_results = []

    xgb_model = train_xgboost(X, y, params=cfg.get("xgboost_params"))
    xgb_res   = evaluate_model(xgb_model, X, y, model_name="XGBoost", output_dir=out_dir)
    all_results.append(xgb_res)
    joblib.dump(xgb_model, os.path.join(out_dir, "xgboost_triage.joblib"))

    lgb_model = train_lightgbm(X, y, params=cfg.get("lightgbm_params"))
    lgb_res   = evaluate_model(lgb_model, X, y, model_name="LightGBM", output_dir=out_dir)
    all_results.append(lgb_res)
    joblib.dump(lgb_model, os.path.join(out_dir, "lightgbm_triage.joblib"))

    compare_models(all_results, output_dir=out_dir)

    # Pick best model
    best_model = xgb_model if xgb_res["pr_auc"] >= lgb_res["pr_auc"] else lgb_model
    best_thr   = xgb_res["best_threshold"] if xgb_res["pr_auc"] >= lgb_res["pr_auc"] \
                 else lgb_res["best_threshold"]
    best_name  = "XGBoost" if xgb_res["pr_auc"] >= lgb_res["pr_auc"] else "LightGBM"
    logger.info("Best model: %s  (threshold=%.3f)", best_name, best_thr)

    # ── 5. Score alerts ───────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 5 — Scoring alerts")
    logger.info("=" * 55)
    scored = score_alerts(best_model, X, meta, threshold=best_thr)
    scored.to_csv(os.path.join(out_dir, "scored_alerts.csv"), index=False)
    logger.info(
        "Alerts: %d ESCALATE / %d SUPPRESS",
        (scored["triage_decision"] == "ESCALATE").sum(),
        (scored["triage_decision"] == "SUPPRESS").sum(),
    )

    # ── 6. Explainability ─────────────────────────────────────────────────
    if args.explain:
        logger.info("=" * 55)
        logger.info("STEP 6 — Generating SHAP explanations")
        logger.info("=" * 55)
        explainer   = build_explainer(best_model, X)
        shap_values = compute_shap_values(explainer, X)
        plot_summary(shap_values, X, output_dir=out_dir)
        export_explanations(shap_values, X, scored, output_dir=out_dir)

    logger.info("=" * 55)
    logger.info("Pipeline complete. Outputs in ./%s/", out_dir)
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
