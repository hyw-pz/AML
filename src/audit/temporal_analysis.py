"""
temporal_analysis.py
--------------------
Tracks false positive rate over time and detects anomalous spikes.

Core questions:
  1. Is the overall FP rate stable, improving, or worsening?
  2. Are there specific periods where FP rate spiked?
     (Could signal rule changes, new customer cohorts, or data issues)
  3. Does alert volume follow expected patterns (weekday/weekend)?
  4. Is there evidence of model or data drift?

This is an early-warning diagnostic — the kind of monitoring a data science
team runs continuously for each client deployment.

Input:
  alerts DataFrame with columns:
    alert_type, is_laundering, account_id, alert_timestamp

Output:
  monthly_stats DataFrame
  Trend + anomaly chart
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

# Anomaly detection: flag periods where FP rate deviates > N std devs from rolling mean
ANOMALY_WINDOW    = 3   # months rolling baseline
ANOMALY_THRESHOLD = 2.0 # standard deviations


# ── Time aggregation ──────────────────────────────────────────────────────────

def compute_monthly_stats(alerts: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate alerts by calendar month.

    Returns DataFrame with columns:
        period, total_alerts, true_positives, false_positives,
        fp_rate, tp_rate, month_over_month_fp_change
    """
    alerts = alerts.copy()
    alerts["alert_timestamp"] = pd.to_datetime(alerts["alert_timestamp"])
    alerts["period"] = alerts["alert_timestamp"].dt.to_period("M")

    monthly = (
        alerts.groupby("period")
        .agg(
            total_alerts   = ("is_laundering", "count"),
            true_positives = ("is_laundering", "sum"),
        )
        .reset_index()
    )
    monthly["false_positives"] = monthly["total_alerts"] - monthly["true_positives"]
    monthly["fp_rate"]         = monthly["false_positives"] / monthly["total_alerts"].clip(lower=1)
    monthly["tp_rate"]         = monthly["true_positives"]  / monthly["total_alerts"].clip(lower=1)
    monthly["period_str"]      = monthly["period"].astype(str)

    # Month-over-month change in FP rate
    monthly["mom_fp_change"] = monthly["fp_rate"].diff()

    logger.info("Monthly stats computed: %d periods.", len(monthly))
    return monthly


def compute_weekly_stats(alerts: pd.DataFrame) -> pd.DataFrame:
    """Weekly aggregation — for detecting day-of-week patterns."""
    alerts = alerts.copy()
    alerts["alert_timestamp"] = pd.to_datetime(alerts["alert_timestamp"])
    alerts["period"] = alerts["alert_timestamp"].dt.to_period("W")

    weekly = (
        alerts.groupby("period")
        .agg(
            total_alerts   = ("is_laundering", "count"),
            true_positives = ("is_laundering", "sum"),
        )
        .reset_index()
    )
    weekly["fp_rate"]    = (weekly["total_alerts"] - weekly["true_positives"]) / weekly["total_alerts"].clip(lower=1)
    weekly["period_str"] = weekly["period"].astype(str)
    return weekly


def compute_dow_stats(alerts: pd.DataFrame) -> pd.DataFrame:
    """Day-of-week alert volume and FP rate."""
    alerts = alerts.copy()
    alerts["alert_timestamp"] = pd.to_datetime(alerts["alert_timestamp"])
    alerts["dow"] = alerts["alert_timestamp"].dt.day_name()
    alerts["dow_num"] = alerts["alert_timestamp"].dt.dayofweek

    dow = (
        alerts.groupby(["dow_num", "dow"])
        .agg(total_alerts=("is_laundering", "count"), true_positives=("is_laundering", "sum"))
        .reset_index()
        .sort_values("dow_num")
    )
    dow["fp_rate"] = (dow["total_alerts"] - dow["true_positives"]) / dow["total_alerts"].clip(lower=1)
    return dow


# ── Anomaly detection ─────────────────────────────────────────────────────────

def detect_fp_anomalies(
    monthly: pd.DataFrame,
    window: int = ANOMALY_WINDOW,
    threshold: float = ANOMALY_THRESHOLD,
) -> pd.DataFrame:
    """
    Flag months where FP rate is anomalously high relative to
    a rolling baseline (rolling mean ± threshold * rolling std).

    Returns monthly DataFrame with added columns:
        rolling_mean_fp, rolling_std_fp, upper_bound, is_anomaly
    """
    monthly = monthly.copy().sort_values("period")
    monthly["rolling_mean_fp"] = monthly["fp_rate"].rolling(window, min_periods=1).mean()
    monthly["rolling_std_fp"]  = monthly["fp_rate"].rolling(window, min_periods=2).std().fillna(0)
    monthly["upper_bound"]     = monthly["rolling_mean_fp"] + threshold * monthly["rolling_std_fp"]
    monthly["is_anomaly"]      = monthly["fp_rate"] > monthly["upper_bound"]

    n_anomalies = monthly["is_anomaly"].sum()
    if n_anomalies:
        periods = monthly.loc[monthly["is_anomaly"], "period_str"].tolist()
        logger.info("Anomalous FP spike detected in: %s", ", ".join(periods))
    else:
        logger.info("No anomalous FP spikes detected.")

    return monthly


def fit_trend_line(monthly: pd.DataFrame) -> Tuple[float, float, float]:
    """
    Fit a linear trend to the monthly FP rate.
    Returns (slope, intercept, p_value).
    Slope > 0 means FP rate is worsening over time.
    """
    x = np.arange(len(monthly))
    y = monthly["fp_rate"].values
    slope, intercept, r, p, _ = scipy_stats.linregress(x, y)
    direction = "worsening ↑" if slope > 0 else "improving ↓"
    significance = "significant" if p < 0.05 else "not statistically significant"
    logger.info(
        "FP rate trend: %s (slope=%.4f per month, p=%.3f, %s)",
        direction, slope, p, significance,
    )
    return slope, intercept, p


# ── Findings ──────────────────────────────────────────────────────────────────

def temporal_findings(monthly: pd.DataFrame) -> list[str]:
    """Plain-language findings for the HTML report."""
    findings = []
    monthly_a = detect_fp_anomalies(monthly)

    # Trend
    slope, _, p = fit_trend_line(monthly)
    if p < 0.05:
        direction = "increasing" if slope > 0 else "decreasing"
        per_month = abs(slope) * 100
        findings.append(
            f"FP rate shows a statistically significant <strong>{direction}</strong> trend "
            f"of <strong>{per_month:.1f} percentage points per month</strong> (p={p:.3f}). "
            + ("Investigate recent rule changes or new customer cohorts."
               if slope > 0 else "Improvement may reflect model tuning.")
        )
    else:
        findings.append(
            "FP rate trend is <strong>stable</strong> over the analysis period "
            f"(p={p:.3f}) — no systematic drift detected."
        )

    # Anomalies
    anomalies = monthly_a[monthly_a["is_anomaly"]]
    if not anomalies.empty:
        worst = anomalies.loc[anomalies["fp_rate"].idxmax()]
        findings.append(
            f"FP rate spiked anomalously in <strong>{worst['period_str']}</strong> "
            f"({worst['fp_rate']*100:.1f}% vs rolling baseline of "
            f"{worst['rolling_mean_fp']*100:.1f}%). "
            f"Recommend investigating rule changes or data quality issues in that period."
        )

    # Peak vs trough
    peak  = monthly.loc[monthly["fp_rate"].idxmax()]
    trough = monthly.loc[monthly["fp_rate"].idxmin()]
    findings.append(
        f"FP rate ranged from <strong>{trough['fp_rate']*100:.1f}%</strong> "
        f"({trough['period_str']}) to <strong>{peak['fp_rate']*100:.1f}%</strong> "
        f"({peak['period_str']}) — a {(peak['fp_rate']-trough['fp_rate'])*100:.1f}pp spread."
    )

    return findings


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_fp_trend(
    monthly: pd.DataFrame,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Line chart of monthly FP rate with:
      - rolling mean baseline
      - anomaly threshold band
      - annotated spike points
    """
    monthly_a = detect_fp_anomalies(monthly)
    x = range(len(monthly_a))

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 1]})

    # Top: FP rate trend
    ax = axes[0]
    ax.plot(x, monthly_a["fp_rate"] * 100,
            color="#e63946", lw=2, marker="o", markersize=4, label="Monthly FP Rate")
    ax.plot(x, monthly_a["rolling_mean_fp"] * 100,
            color="#457b9d", lw=1.5, linestyle="--", label=f"{ANOMALY_WINDOW}M Rolling Mean")
    ax.fill_between(x,
                    monthly_a["rolling_mean_fp"] * 100,
                    monthly_a["upper_bound"] * 100,
                    alpha=0.15, color="#e63946", label="Anomaly threshold")

    # Annotate anomalies
    anomalies = monthly_a[monthly_a["is_anomaly"]]
    for i, row in anomalies.iterrows():
        idx = monthly_a.index.get_loc(i)
        ax.annotate(
            f"Spike\n{row['period_str']}",
            xy=(idx, row["fp_rate"] * 100),
            xytext=(idx + 0.3, row["fp_rate"] * 100 + 2),
            fontsize=7, color="#e63946",
            arrowprops=dict(arrowstyle="->", color="#e63946", lw=1),
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(monthly_a["period_str"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("Monthly FP Rate Trend & Anomaly Detection", fontsize=12, pad=12)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    sns.despine(ax=ax)

    # Bottom: alert volume
    ax2 = axes[1]
    ax2.bar(x, monthly_a["total_alerts"], color="#457b9d", alpha=0.7, width=0.7)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(monthly_a["period_str"], rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("Alert Volume")
    ax2.set_title("Monthly Alert Volume", fontsize=10)
    sns.despine(ax=ax2)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("FP trend chart saved to %s", output_path)
    return fig


def plot_dow_pattern(
    dow_stats: pd.DataFrame,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart of alert volume and FP rate by day of week."""
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()

    ax1.bar(dow_stats["dow"], dow_stats["total_alerts"],
            color="#457b9d", alpha=0.6, width=0.5, label="Alert volume")
    ax2.plot(dow_stats["dow"], dow_stats["fp_rate"] * 100,
             color="#e63946", lw=2, marker="o", label="FP Rate %")

    ax1.set_ylabel("Alert Volume")
    ax2.set_ylabel("FP Rate (%)")
    ax1.set_title("Alert Volume and FP Rate by Day of Week", fontsize=12, pad=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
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
    if not os.path.exists(alerts_path):
        logger.error("Missing %s", alerts_path)
        sys.exit(1)

    alerts  = pd.read_csv(alerts_path)
    monthly = compute_monthly_stats(alerts)
    dow     = compute_dow_stats(alerts)

    os.makedirs("outputs", exist_ok=True)
    plot_fp_trend(monthly,  output_path="outputs/fp_trend.png")
    plot_dow_pattern(dow,   output_path="outputs/dow_pattern.png")

    for finding in temporal_findings(monthly):
        print("•", finding)
