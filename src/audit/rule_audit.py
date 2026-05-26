"""
rule_audit.py
-------------
Per-rule diagnostic: which rules are generating the most false positives,
and what is the analyst cost of each?

Core questions answered:
  1. How many alerts does each rule fire?
  2. What fraction are true positives (precision)?
  3. How many analyst-hours are wasted per rule per month?
  4. What would happen to recall if we raised a rule's threshold by X%?

Input:
  alerts DataFrame with columns:
    alert_type      str    e.g. "STRUCTURING", "FAN_OUT"
    is_laundering   int    ground truth: 1 = true positive, 0 = false positive
    account_id      str
    alert_timestamp str

Output:
  rule_summary DataFrame — one row per rule with all metrics
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

logger = logging.getLogger(__name__)

# Assumption: each alert review takes ~15 minutes of analyst time
DEFAULT_MINUTES_PER_REVIEW = 15
DEFAULT_ANALYST_HOURLY_RATE = 75  # USD


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_rule_metrics(
    alerts: pd.DataFrame,
    minutes_per_review: int = DEFAULT_MINUTES_PER_REVIEW,
    analyst_hourly_rate: float = DEFAULT_ANALYST_HOURLY_RATE,
) -> pd.DataFrame:
    """
    Compute per-rule performance metrics.

    Returns DataFrame with columns:
        rule, total_alerts, true_positives, false_positives,
        precision, recall (of rule vs all TPs),
        fp_rate, analyst_hours_wasted, cost_per_tp_found (USD)
    """
    if "is_laundering" not in alerts.columns:
        raise ValueError("alerts must contain 'is_laundering' column (ground truth).")

    total_tp = alerts["is_laundering"].sum()
    rows = []

    for rule, group in alerts.groupby("alert_type"):
        tp = group["is_laundering"].sum()
        fp = len(group) - tp
        total = len(group)

        precision      = tp / total if total > 0 else 0.0
        recall         = tp / total_tp if total_tp > 0 else 0.0
        fp_rate        = fp / total if total > 0 else 0.0
        hours_wasted   = (fp * minutes_per_review) / 60
        cost_per_tp    = (total * minutes_per_review / 60 * analyst_hourly_rate) / max(tp, 1)

        rows.append({
            "rule":                 rule,
            "total_alerts":         total,
            "true_positives":       int(tp),
            "false_positives":      int(fp),
            "precision":            round(precision, 4),
            "recall":               round(recall, 4),
            "fp_rate":              round(fp_rate, 4),
            "analyst_hours_wasted": round(hours_wasted, 1),
            "cost_per_tp_usd":      round(cost_per_tp, 0),
        })

    summary = pd.DataFrame(rows).sort_values("analyst_hours_wasted", ascending=False)
    logger.info("Rule audit complete — %d rules analysed.", len(summary))
    return summary


def top_offending_rules(summary: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Return the n rules with the highest analyst hours wasted."""
    return summary.nlargest(n, "analyst_hours_wasted")


# ── Threshold sensitivity ─────────────────────────────────────────────────────

def threshold_sensitivity(
    alerts: pd.DataFrame,
    rule: str,
    rule_score_col: str = "rule_score",
    steps: int = 20,
) -> pd.DataFrame:
    """
    Simulate the precision / recall trade-off if we raise the minimum
    rule_score required to generate an alert for a given rule.

    Returns DataFrame: threshold, precision, recall, alerts_suppressed_pct
    """
    rule_alerts = alerts[alerts["alert_type"] == rule].copy()
    if rule_alerts.empty:
        logger.warning("No alerts found for rule: %s", rule)
        return pd.DataFrame()

    total_tp = rule_alerts["is_laundering"].sum()
    thresholds = np.linspace(
        rule_alerts[rule_score_col].min(),
        rule_alerts[rule_score_col].max(),
        steps,
    )

    rows = []
    for thr in thresholds:
        remaining = rule_alerts[rule_alerts[rule_score_col] >= thr]
        tp = remaining["is_laundering"].sum()
        total = len(remaining)
        rows.append({
            "threshold":              round(thr, 3),
            "alerts_remaining":       total,
            "true_positives":         int(tp),
            "precision":              round(tp / total if total > 0 else 0, 4),
            "recall":                 round(tp / total_tp if total_tp > 0 else 0, 4),
            "alerts_suppressed_pct":  round((1 - total / len(rule_alerts)) * 100, 1),
        })

    return pd.DataFrame(rows)


def find_optimal_threshold(
    sensitivity_df: pd.DataFrame,
    min_recall: float = 0.90,
) -> dict:
    """
    Among thresholds that maintain recall >= min_recall,
    find the one that maximises precision (i.e. reduces FPs most).
    """
    candidates = sensitivity_df[sensitivity_df["recall"] >= min_recall]
    if candidates.empty:
        logger.warning("No threshold satisfies min_recall=%.2f", min_recall)
        return {}
    best = candidates.loc[candidates["precision"].idxmax()]
    return best.to_dict()


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_rule_precision_bar(
    summary: pd.DataFrame,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Horizontal bar chart: precision per rule, coloured by severity."""
    fig, ax = plt.subplots(figsize=(9, 4))

    colors = ["#e63946" if p < 0.15 else "#f4a261" if p < 0.30 else "#2a9d8f"
              for p in summary["precision"]]

    bars = ax.barh(summary["rule"], summary["precision"] * 100, color=colors, height=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)

    ax.set_xlabel("Precision (%)")
    ax.set_title("Rule Precision — % of Alerts That Are True Positives", fontsize=12, pad=12)
    ax.axvline(15, color="#e63946", linestyle="--", linewidth=1, alpha=0.6, label="15% threshold")
    ax.legend(fontsize=8)
    ax.set_xlim(0, max(summary["precision"] * 100) * 1.25)
    ax.invert_yaxis()
    sns.despine(left=True, bottom=False)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Rule precision chart saved to %s", output_path)
    return fig


def plot_analyst_cost(
    summary: pd.DataFrame,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Stacked bar: true positive vs false positive alerts per rule."""
    fig, ax = plt.subplots(figsize=(9, 4))

    rules = summary["rule"]
    tp    = summary["true_positives"]
    fp    = summary["false_positives"]

    ax.barh(rules, fp, color="#e63946", height=0.55, label="False Positives (wasted)")
    ax.barh(rules, tp, left=fp, color="#2a9d8f", height=0.55, label="True Positives (value)")

    ax.set_xlabel("Number of Alerts")
    ax.set_title("Alert Composition per Rule", fontsize=12, pad=12)
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    sns.despine(left=True, bottom=False)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Analyst cost chart saved to %s", output_path)
    return fig


def plot_threshold_sensitivity(
    sensitivity_df: pd.DataFrame,
    rule_name: str,
    optimal: Optional[dict] = None,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Precision-recall trade-off as threshold increases."""
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax2 = ax1.twinx()

    ax1.plot(sensitivity_df["threshold"], sensitivity_df["precision"] * 100,
             color="#e63946", lw=2, label="Precision")
    ax1.plot(sensitivity_df["threshold"], sensitivity_df["recall"] * 100,
             color="#2a9d8f", lw=2, label="Recall")
    ax2.plot(sensitivity_df["threshold"], sensitivity_df["alerts_suppressed_pct"],
             color="#457b9d", lw=1.5, linestyle="--", label="Alerts suppressed %")

    if optimal:
        ax1.axvline(optimal["threshold"], color="black", linestyle=":", lw=1.5,
                    label=f"Optimal threshold = {optimal['threshold']:.2f}")

    ax1.set_xlabel("Rule Score Threshold")
    ax1.set_ylabel("Precision / Recall (%)")
    ax2.set_ylabel("Alerts Suppressed (%)")
    ax1.set_title(f"Threshold Sensitivity — {rule_name}", fontsize=12, pad=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower right")

    sns.despine()
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Threshold sensitivity chart saved to %s", output_path)
    return fig


# ── Summary text ──────────────────────────────────────────────────────────────

def rule_audit_findings(summary: pd.DataFrame) -> list[str]:
    """
    Return a list of plain-language finding strings for the HTML report.
    """
    findings = []
    worst = summary.iloc[0]
    findings.append(
        f"<strong>{worst['rule']}</strong> is the costliest rule: "
        f"{int(worst['analyst_hours_wasted'])} analyst hours wasted per period "
        f"at only <strong>{worst['precision']*100:.1f}% precision</strong>."
    )

    high_fp = summary[summary["fp_rate"] > 0.85]
    if not high_fp.empty:
        names = ", ".join(f"<em>{r}</em>" for r in high_fp["rule"])
        findings.append(
            f"{names} {'have' if len(high_fp) > 1 else 'has'} a false positive rate "
            f"above 85% — these rules alone account for "
            f"{int(high_fp['false_positives'].sum())} wasted reviews."
        )

    best = summary.loc[summary["precision"].idxmax()]
    findings.append(
        f"<strong>{best['rule']}</strong> performs best at "
        f"{best['precision']*100:.1f}% precision — "
        f"consider using its logic as a template for tightening other rules."
    )

    return findings


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os, sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    alerts_path = os.path.join("data", "processed", "alerts_with_labels.csv")
    if not os.path.exists(alerts_path):
        logger.error("Missing %s — run scripts/run_audit.py first.", alerts_path)
        sys.exit(1)

    alerts  = pd.read_csv(alerts_path)
    summary = compute_rule_metrics(alerts)
    print(summary.to_string(index=False))

    os.makedirs("outputs", exist_ok=True)
    plot_rule_precision_bar(summary, output_path="outputs/rule_precision.png")
    plot_analyst_cost(summary,       output_path="outputs/analyst_cost.png")
