"""
run_audit.py
------------
End-to-end AML alert audit pipeline.

Usage:
    python scripts/run_audit.py
    python scripts/run_audit.py --data data/raw/HI-Small_Trans.csv --no-open
"""

import argparse
import logging
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.audit.rule_audit      import (
    compute_rule_metrics, plot_rule_precision_bar, plot_analyst_cost,
    rule_audit_findings, threshold_sensitivity, find_optimal_threshold,
)
from src.audit.segment_analysis import (
    full_segment_report, plot_segment_heatmap, segment_findings,
)
from src.audit.temporal_analysis import (
    compute_monthly_stats, compute_dow_stats,
    plot_fp_trend, temporal_findings,
)
from src.report.report_generator import generate_report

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


def load_and_prepare(data_path: str):
    """
    Load IBM AMLworld CSV and simulate alerts using the rule engine.
    In a real engagement, alerts would come from the bank's existing system.
    """
    logger.info("Loading transactions from %s ...", data_path)
    txns = pd.read_csv(data_path)

    # Normalise column names
    txns = txns.rename(columns={
        "Timestamp":          "timestamp",
        "Account":            "account_id",
        "Account.1":          "counterparty_id",
        "Amount Received":    "amount",
        "Payment Format":     "payment_format",
        "Is Laundering":      "is_laundering",
    })
    txns["tx_id"]   = txns.index.astype(str)
    txns["tx_type"] = "debit"

    logger.info("Loaded %d transactions  (%d laundering)",
                len(txns), txns["is_laundering"].sum())

    # Generate alerts via rule engine
    from src.rules.rule_engine import run_all_rules
    alerts = run_all_rules(txns)

    if alerts.empty:
        logger.error("No alerts generated — check transaction data format.")
        sys.exit(1)

    # Join ground truth label: alert is TP if any of its supporting txns is laundering
    tx_label = txns.set_index("tx_id")["is_laundering"].astype(int).to_dict()

    def alert_label(row):
        ids = str(row.get("supporting_tx_ids", "")).split(",")
        return int(any(tx_label.get(i.strip(), 0) for i in ids))

    alerts["is_laundering"] = alerts.apply(alert_label, axis=1)

    proc_dir = os.path.join("data", "processed")
    os.makedirs(proc_dir, exist_ok=True)
    alerts.to_csv(os.path.join(proc_dir, "alerts_with_labels.csv"), index=False)
    logger.info("Alerts with labels saved  (%d total, %d TP, %d FP)",
                len(alerts), alerts["is_laundering"].sum(),
                (alerts["is_laundering"] == 0).sum())

    return txns, alerts


def main():
    parser = argparse.ArgumentParser(description="AML Alert Audit Pipeline")
    parser.add_argument("--config",  default="configs/config.yaml")
    parser.add_argument("--data",    default=None,
                        help="Path to IBM AMLworld CSV (overrides config)")
    parser.add_argument("--no-open", action="store_true",
                        help="Don't auto-open the HTML report")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    data_dir = cfg.get("data_dir", os.path.join("data", "raw"))
    out_dir  = cfg.get("output_dir", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # Resolve data path
    if args.data:
        data_path = args.data
    else:
        for fname in ["HI-Small_Trans.csv", "LI-Small_Trans.csv",
                      "HI-Large_Trans.csv", "LI-Large_Trans.csv"]:
            candidate = os.path.join(data_dir, fname)
            if os.path.exists(candidate):
                data_path = candidate
                break
        else:
            logger.error(
                "No IBM AMLworld CSV found in %s.\n"
                "Download from: https://www.kaggle.com/datasets/"
                "ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
                data_dir,
            )
            sys.exit(1)

    dataset_name = os.path.basename(data_path).replace(".csv", "")

    # ── Load + generate alerts ─────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 1 — Loading data & generating alerts")
    logger.info("=" * 55)
    txns, alerts = load_and_prepare(data_path)

    # ── Rule audit ─────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 2 — Rule audit")
    logger.info("=" * 55)
    rule_summary     = compute_rule_metrics(alerts)
    rule_precision_f = plot_rule_precision_bar(rule_summary)
    rule_cost_f      = plot_analyst_cost(rule_summary)
    r_findings       = rule_audit_findings(rule_summary)

    # Threshold sensitivity for worst rule
    worst_rule = rule_summary.iloc[0]["rule"]
    sens_df    = threshold_sensitivity(alerts, worst_rule)
    if not sens_df.empty:
        optimal = find_optimal_threshold(sens_df, min_recall=0.90)
        logger.info("Optimal threshold for %s: %s", worst_rule, optimal)
        sens_df.to_csv(os.path.join(out_dir, f"threshold_sensitivity_{worst_rule}.csv"), index=False)

    # ── Segment analysis ───────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 3 — Segment analysis")
    logger.info("=" * 55)
    seg_report   = full_segment_report(alerts, txns)
    seg_heatmap  = plot_segment_heatmap(seg_report)
    s_findings   = segment_findings(seg_report)

    # ── Temporal analysis ──────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 4 — Temporal drift analysis")
    logger.info("=" * 55)
    monthly_stats = compute_monthly_stats(alerts)
    temporal_fig  = plot_fp_trend(monthly_stats)
    t_findings    = temporal_findings(monthly_stats)

    # ── Generate report ────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 5 — Generating HTML report")
    logger.info("=" * 55)
    report_path = generate_report(
        rule_summary       = rule_summary,
        rule_precision_fig = rule_precision_f,
        rule_cost_fig      = rule_cost_f,
        segment_report     = seg_report,
        segment_heatmap_fig= seg_heatmap,
        monthly_stats      = monthly_stats,
        temporal_fig       = temporal_fig,
        rule_findings      = r_findings,
        segment_findings   = s_findings,
        temporal_findings_list = t_findings,
        dataset_name       = dataset_name,
        output_path        = os.path.join(out_dir, "aml_audit_report.html"),
        auto_open          = not args.no_open,
    )

    logger.info("=" * 55)
    logger.info("Audit complete → %s", report_path)
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
