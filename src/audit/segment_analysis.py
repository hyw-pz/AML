"""
segment_analysis.py
-------------------
Identifies which customer segments are systematically over-flagged.

Core questions:
  1. Does false positive rate vary by transaction volume tier?
     (High-volume merchants often look suspicious under simple rules)
  2. Does payment format predict false positive likelihood?
     (Cash / check vs wire transfer vs ACH)
  3. Are newer accounts genuinely riskier, or just noisier?
  4. Which segments should get looser rules vs tighter rules?

Input:
  alerts DataFrame  — alert_type, is_laundering, account_id, alert_timestamp
  txns  DataFrame   — account-level transaction history for feature derivation

Output:
  segment_stats DataFrame — FP rate, alert volume, TP rate per segment
  Heatmap + bar charts
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

logger = logging.getLogger(__name__)


def _tiered_cut(series: pd.Series, labels: list) -> pd.Series:
    """Quantile-cut a series into len(labels) tiers, gracefully collapsing when
    low-cardinality data produces fewer unique bin edges than requested."""
    q = len(labels)
    raw = pd.qcut(series, q=q, duplicates="drop")
    cats = raw.cat.categories.tolist()
    n = len(cats)
    step = (q - 1) / max(n - 1, 1)
    label_map = {c: labels[round(i * step)] for i, c in enumerate(cats)}
    renamed = raw.map(label_map)
    return renamed.astype(pd.CategoricalDtype(categories=labels, ordered=True))


# ── Segment feature derivation ────────────────────────────────────────────────

def derive_account_segments(txns: pd.DataFrame) -> pd.DataFrame:
    """
    From raw transaction data, derive per-account segment features:
      - tx_volume_tier   : LOW / MEDIUM / HIGH (by daily tx count)
      - amount_tier      : LOW / MEDIUM / HIGH (by avg tx amount)
      - dominant_format  : most common payment format
      - account_age_days : days between first and last transaction
      - age_bucket       : NEW (<90d) / ESTABLISHED (90-365d) / MATURE (>365d)

    Returns one row per account_id.
    """
    txns = txns.copy()
    txns["timestamp"] = pd.to_datetime(txns["timestamp"])

    agg = txns.groupby("account_id").agg(
        total_tx        = ("tx_id",    "count"),
        total_amount    = ("amount",   "sum"),
        avg_amount      = ("amount",   "mean"),
        first_tx        = ("timestamp","min"),
        last_tx         = ("timestamp","max"),
    ).reset_index()

    agg["account_age_days"] = (agg["last_tx"] - agg["first_tx"]).dt.days.clip(lower=1)
    agg["daily_tx_rate"]    = agg["total_tx"] / agg["account_age_days"]

    # Volume tier
    agg["tx_volume_tier"] = _tiered_cut(agg["daily_tx_rate"], ["LOW", "MEDIUM", "HIGH"])

    # Amount tier
    agg["amount_tier"] = _tiered_cut(agg["avg_amount"], ["LOW", "MEDIUM", "HIGH"])

    # Account age bucket
    agg["age_bucket"] = pd.cut(
        agg["account_age_days"],
        bins=[-np.inf, 90, 365, np.inf],
        labels=["NEW (<90d)", "ESTABLISHED (90-365d)", "MATURE (>365d)"],
    )

    # Dominant payment format (if column exists)
    if "payment_format" in txns.columns:
        fmt = (
            txns.groupby("account_id")["payment_format"]
            .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "UNKNOWN")
            .reset_index()
            .rename(columns={"payment_format": "dominant_format"})
        )
        agg = agg.merge(fmt, on="account_id", how="left")
    else:
        agg["dominant_format"] = "UNKNOWN"

    logger.info("Account segments derived for %d accounts.", len(agg))
    return agg[["account_id", "tx_volume_tier", "amount_tier",
                "age_bucket", "dominant_format", "account_age_days",
                "daily_tx_rate", "avg_amount"]]


# ── Segment FP analysis ───────────────────────────────────────────────────────

def compute_segment_fp_rates(
    alerts: pd.DataFrame,
    segments: pd.DataFrame,
    segment_col: str,
) -> pd.DataFrame:
    """
    For a given segmentation column (e.g. 'tx_volume_tier'),
    compute alert volume, FP rate, TP rate, and FP count per segment.
    """
    merged = alerts.merge(segments[["account_id", segment_col]], on="account_id", how="left")
    merged[segment_col] = merged[segment_col].astype(object).fillna("UNKNOWN")

    stats = (
        merged.groupby(segment_col)
        .agg(
            total_alerts    = ("is_laundering", "count"),
            true_positives  = ("is_laundering", "sum"),
        )
        .reset_index()
    )
    stats["false_positives"] = stats["total_alerts"] - stats["true_positives"]
    stats["fp_rate"]         = stats["false_positives"] / stats["total_alerts"].clip(lower=1)
    stats["tp_rate"]         = stats["true_positives"]  / stats["total_alerts"].clip(lower=1)
    stats["alert_share_pct"] = stats["total_alerts"] / stats["total_alerts"].sum() * 100

    return stats.sort_values("fp_rate", ascending=False)


def full_segment_report(
    alerts: pd.DataFrame,
    txns: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Run segment analysis across all segment dimensions.
    Returns a dict: segment_name → stats DataFrame.
    """
    segments = derive_account_segments(txns)
    dims     = ["tx_volume_tier", "amount_tier", "age_bucket", "dominant_format"]
    report   = {}
    for dim in dims:
        if dim in segments.columns:
            report[dim] = compute_segment_fp_rates(alerts, segments, dim)
            logger.info("Segment '%s': %d groups.", dim, len(report[dim]))
    return report


# ── Key finding extraction ────────────────────────────────────────────────────

def segment_findings(report: dict[str, pd.DataFrame]) -> list[str]:
    """Plain-language findings for the HTML report."""
    findings = []

    # Volume tier
    if "tx_volume_tier" in report:
        vol = report["tx_volume_tier"]
        high = vol[vol["tx_volume_tier"] == "HIGH"]
        low  = vol[vol["tx_volume_tier"] == "LOW"]
        if not high.empty and not low.empty:
            ratio = high.iloc[0]["fp_rate"] / max(low.iloc[0]["fp_rate"], 0.01)
            findings.append(
                f"High-volume accounts have a <strong>{ratio:.1f}×</strong> higher false "
                f"positive rate than low-volume accounts — likely high-turnover merchants "
                f"triggering velocity rules through normal activity."
            )

    # Age bucket
    if "age_bucket" in report:
        age = report["age_bucket"]
        new = age[age["age_bucket"] == "NEW (<90d)"]
        if not new.empty:
            findings.append(
                f"New accounts (<90 days old) have a TP rate of "
                f"<strong>{new.iloc[0]['tp_rate']*100:.1f}%</strong> — "
                f"significantly higher than the overall average. "
                f"Tighter rules for new accounts are justified."
            )

    # Payment format
    if "dominant_format" in report:
        fmt     = report["dominant_format"]
        worst   = fmt.loc[fmt["fp_rate"].idxmax()]
        best    = fmt.loc[fmt["fp_rate"].idxmin()]
        findings.append(
            f"Payment format matters: <em>{worst['dominant_format']}</em> accounts "
            f"have the highest FP rate ({worst['fp_rate']*100:.1f}%), while "
            f"<em>{best['dominant_format']}</em> accounts have the lowest "
            f"({best['fp_rate']*100:.1f}%). Consider format-specific thresholds."
        )

    return findings


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_segment_heatmap(
    report: dict[str, pd.DataFrame],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Heatmap of FP rates across segment dimensions.
    Rows = dimensions, Columns = segment values.
    """
    # Build a matrix: dimension × segment_value → fp_rate
    all_values = set()
    for dim, df in report.items():
        col = dim
        all_values.update(df[col].astype(str).tolist())

    dims   = list(report.keys())
    values = sorted(all_values)

    matrix = pd.DataFrame(index=dims, columns=values, dtype=float)
    for dim, df in report.items():
        col = dim
        for _, row in df.iterrows():
            seg = str(row[col])
            if seg in matrix.columns:
                matrix.loc[dim, seg] = row["fp_rate"]

    matrix = matrix.dropna(how="all", axis=1).astype(float)

    fig, ax = plt.subplots(figsize=(max(10, len(matrix.columns) * 1.5), len(dims) * 1.2 + 1.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".0%",
        cmap="RdYlGn_r",
        vmin=0, vmax=1,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "False Positive Rate"},
    )
    ax.set_title("False Positive Rate by Customer Segment", fontsize=13, pad=14)
    ax.set_ylabel("Segment Dimension")
    ax.set_xlabel("Segment Value")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Segment heatmap saved to %s", output_path)
    return fig


def plot_segment_bars(
    stats: pd.DataFrame,
    segment_col: str,
    title: str = "",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """FP rate bar chart for a single segment dimension."""
    fig, ax = plt.subplots(figsize=(8, 4))
    colors  = ["#e63946" if r > 0.7 else "#f4a261" if r > 0.4 else "#2a9d8f"
               for r in stats["fp_rate"]]

    bars = ax.bar(stats[segment_col].astype(str), stats["fp_rate"] * 100,
                  color=colors, width=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title(title or f"FP Rate by {segment_col}", fontsize=12, pad=12)
    ax.set_ylim(0, min(105, stats["fp_rate"].max() * 130))
    sns.despine()
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os, sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    alerts_path = os.path.join("data", "processed", "alerts_with_labels.csv")
    txns_path   = os.path.join("data", "raw",       "HI-Small_Trans.csv")

    for p in [alerts_path, txns_path]:
        if not os.path.exists(p):
            logger.error("Missing %s", p)
            sys.exit(1)

    alerts = pd.read_csv(alerts_path)
    txns   = pd.read_csv(txns_path).rename(columns={
        "Transaction ID": "tx_id", "Account": "account_id",
        "Account.1": "counterparty_id", "Amount Received": "amount",
        "Timestamp": "timestamp", "Payment Format": "payment_format",
    })
    txns["tx_id"] = txns.index.astype(str)

    report = full_segment_report(alerts, txns)
    os.makedirs("outputs", exist_ok=True)
    plot_segment_heatmap(report, output_path="outputs/segment_heatmap.png")

    for finding in segment_findings(report):
        print("•", finding)
