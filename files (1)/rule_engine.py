"""
rule_engine.py
--------------
Rule-based AML alert generation.

Implements five core money laundering typologies:
  1. Structuring     — transactions just below reporting threshold
  2. Fan-out         — rapid distribution to many recipients
  3. Fan-in          — many senders funnelling into one account
  4. Cycling         — funds returning to originating account
  5. Round-tripping  — near-identical amount sent and received

Each rule returns a DataFrame of triggered alerts with:
  - account_id
  - alert_type
  - alert_timestamp
  - supporting_tx_ids
  - rule_score  (0–1, rough severity signal for ML downstream)
"""

import pandas as pd
import numpy as np
from typing import Optional
import logging

logger = logging.getLogger(__name__)


# ── Constants (override via config.yaml) ──────────────────────────────────────

REPORTING_THRESHOLD = 10_000       # USD — typical CTR threshold
STRUCTURING_BAND    = 0.15         # flag txns within 15% below threshold
STRUCTURING_WINDOW  = "24h"        # look-back window
STRUCTURING_MIN_TX  = 3            # minimum txns to trigger

FAN_OUT_WINDOW      = "24h"
FAN_OUT_MIN_RECIP   = 5            # unique recipients

FAN_IN_WINDOW       = "24h"
FAN_IN_MIN_SENDERS  = 5

CYCLING_WINDOW_DAYS = 7
CYCLING_RETURN_FRAC = 0.80         # funds returning >= 80% of sent amount

ROUND_TRIP_WINDOW   = "48h"
ROUND_TRIP_TOL      = 0.05         # within 5% of original amount


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_datetime(df: pd.DataFrame, col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    df[col] = pd.to_datetime(df[col])
    return df


def _flag(df: pd.DataFrame, ids, alert_type: str, score: float) -> pd.DataFrame:
    """Build a standard alert record from a list of (account, tx_ids) tuples."""
    records = []
    for account_id, tx_ids, timestamp in ids:
        records.append(
            {
                "account_id":       account_id,
                "alert_type":       alert_type,
                "alert_timestamp":  timestamp,
                "supporting_tx_ids": tx_ids,
                "rule_score":       score,
            }
        )
    return pd.DataFrame(records)


# ── Rule implementations ──────────────────────────────────────────────────────

def detect_structuring(
    txns: pd.DataFrame,
    threshold: float = REPORTING_THRESHOLD,
    band: float = STRUCTURING_BAND,
    window: str = STRUCTURING_WINDOW,
    min_tx: int = STRUCTURING_MIN_TX,
) -> pd.DataFrame:
    """
    Structuring (smurfing):
    Account makes >= min_tx transactions within (threshold * (1-band), threshold)
    in a rolling window, suggesting deliberate avoidance of reporting threshold.
    """
    txns = _to_datetime(txns)
    lower = threshold * (1 - band)
    upper = threshold

    band_txns = txns[(txns["amount"] >= lower) & (txns["amount"] < upper)].copy()
    band_txns = band_txns.sort_values(["account_id", "timestamp"])

    alerts = []
    for account_id, group in band_txns.groupby("account_id"):
        group = group.set_index("timestamp").sort_index()
        rolling = group["amount"].rolling(window).count()
        triggered = rolling[rolling >= min_tx]
        if not triggered.empty:
            last_ts = triggered.index[-1]
            supporting = group.loc[
                last_ts - pd.Timedelta(window): last_ts, "tx_id"
            ].tolist()
            score = min(1.0, float(triggered.max()) / (min_tx * 2))
            alerts.append((account_id, supporting, last_ts))

    if not alerts:
        return pd.DataFrame()
    return _flag(pd.DataFrame(), alerts, "STRUCTURING", score=0.7)


def detect_fan_out(
    txns: pd.DataFrame,
    window: str = FAN_OUT_WINDOW,
    min_recipients: int = FAN_OUT_MIN_RECIP,
) -> pd.DataFrame:
    """
    Fan-out:
    Account sends funds to >= min_recipients unique counterparties
    within a rolling window — typical layering behaviour.
    """
    txns = _to_datetime(txns)
    out_txns = txns[txns["tx_type"] == "debit"].copy()
    out_txns = out_txns.sort_values(["account_id", "timestamp"])

    alerts = []
    for account_id, group in out_txns.groupby("account_id"):
        group = group.set_index("timestamp").sort_index()
        # Rolling unique counterparty count
        rolling_end = group.index
        for ts in rolling_end:
            start = ts - pd.Timedelta(window)
            window_txns = group.loc[start:ts]
            unique_recip = window_txns["counterparty_id"].nunique()
            if unique_recip >= min_recipients:
                tx_ids = window_txns["tx_id"].tolist()
                score = min(1.0, unique_recip / (min_recipients * 3))
                alerts.append((account_id, tx_ids, ts))
                break  # one alert per account per detection pass

    if not alerts:
        return pd.DataFrame()
    return _flag(pd.DataFrame(), alerts, "FAN_OUT", score=0.65)


def detect_fan_in(
    txns: pd.DataFrame,
    window: str = FAN_IN_WINDOW,
    min_senders: int = FAN_IN_MIN_SENDERS,
) -> pd.DataFrame:
    """
    Fan-in:
    Account receives funds from >= min_senders unique counterparties
    within a rolling window.
    """
    txns = _to_datetime(txns)
    in_txns = txns[txns["tx_type"] == "credit"].copy()
    in_txns = in_txns.sort_values(["account_id", "timestamp"])

    alerts = []
    for account_id, group in in_txns.groupby("account_id"):
        group = group.set_index("timestamp").sort_index()
        for ts in group.index:
            start = ts - pd.Timedelta(window)
            window_txns = group.loc[start:ts]
            unique_senders = window_txns["counterparty_id"].nunique()
            if unique_senders >= min_senders:
                tx_ids = window_txns["tx_id"].tolist()
                score = min(1.0, unique_senders / (min_senders * 3))
                alerts.append((account_id, tx_ids, ts))
                break

    if not alerts:
        return pd.DataFrame()
    return _flag(pd.DataFrame(), alerts, "FAN_IN", score=0.65)


def detect_cycling(
    txns: pd.DataFrame,
    window_days: int = CYCLING_WINDOW_DAYS,
    return_frac: float = CYCLING_RETURN_FRAC,
) -> pd.DataFrame:
    """
    Cycling:
    Account sends amount X, and within window_days receives back >= return_frac * X
    from the same or downstream counterparty — circular flow of funds.

    Implementation: simplified pairwise check on direct counterparties.
    For full graph traversal, see feature_engineering.py (graph features).
    """
    txns = _to_datetime(txns)
    window = pd.Timedelta(days=window_days)

    debits  = txns[txns["tx_type"] == "debit"].copy()
    credits = txns[txns["tx_type"] == "credit"].copy()

    alerts = []
    for account_id, dgroup in debits.groupby("account_id"):
        cgroup = credits[credits["account_id"] == account_id]
        if cgroup.empty:
            continue
        for _, debit_row in dgroup.iterrows():
            sent_to    = debit_row["counterparty_id"]
            sent_amt   = debit_row["amount"]
            sent_time  = debit_row["timestamp"]

            # Look for return credits from that counterparty (direct) within window
            returns = cgroup[
                (cgroup["counterparty_id"] == sent_to)
                & (cgroup["timestamp"] > sent_time)
                & (cgroup["timestamp"] <= sent_time + window)
                & (cgroup["amount"] >= sent_amt * return_frac)
            ]
            if not returns.empty:
                tx_ids = [debit_row["tx_id"]] + returns["tx_id"].tolist()
                alerts.append((account_id, tx_ids, returns.iloc[-1]["timestamp"]))

    if not alerts:
        return pd.DataFrame()
    return _flag(pd.DataFrame(), alerts, "CYCLING", score=0.85)


def detect_round_tripping(
    txns: pd.DataFrame,
    window: str = ROUND_TRIP_WINDOW,
    tolerance: float = ROUND_TRIP_TOL,
) -> pd.DataFrame:
    """
    Round-tripping:
    Account sends amount X and receives back X ± tolerance within window.
    Simpler than cycling — catches direct back-and-forth without intermediate hops.
    """
    txns = _to_datetime(txns)
    window_td = pd.Timedelta(window)

    debits  = txns[txns["tx_type"] == "debit"].copy()
    credits = txns[txns["tx_type"] == "credit"].copy()

    alerts = []
    for account_id, dgroup in debits.groupby("account_id"):
        cgroup = credits[credits["account_id"] == account_id]
        if cgroup.empty:
            continue
        for _, drow in dgroup.iterrows():
            low  = drow["amount"] * (1 - tolerance)
            high = drow["amount"] * (1 + tolerance)
            matches = cgroup[
                (cgroup["amount"] >= low)
                & (cgroup["amount"] <= high)
                & (cgroup["timestamp"] > drow["timestamp"])
                & (cgroup["timestamp"] <= drow["timestamp"] + window_td)
            ]
            if not matches.empty:
                tx_ids = [drow["tx_id"]] + matches["tx_id"].tolist()
                alerts.append((account_id, tx_ids, matches.iloc[0]["timestamp"]))

    if not alerts:
        return pd.DataFrame()
    return _flag(pd.DataFrame(), alerts, "ROUND_TRIP", score=0.75)


# ── Main runner ───────────────────────────────────────────────────────────────

def run_all_rules(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Run all rule detectors on a transaction DataFrame.

    Expected columns in txns:
        tx_id           str   unique transaction id
        account_id      str   originating account
        counterparty_id str   receiving account
        amount          float transaction amount (USD)
        timestamp       str   ISO datetime
        tx_type         str   'debit' | 'credit'

    Returns:
        alerts DataFrame with columns:
            account_id, alert_type, alert_timestamp,
            supporting_tx_ids, rule_score
    """
    logger.info("Running AML rule engine on %d transactions...", len(txns))

    rules = [
        ("STRUCTURING",   detect_structuring),
        ("FAN_OUT",       detect_fan_out),
        ("FAN_IN",        detect_fan_in),
        ("CYCLING",       detect_cycling),
        ("ROUND_TRIP",    detect_round_tripping),
    ]

    all_alerts = []
    for name, fn in rules:
        try:
            result = fn(txns)
            if not result.empty:
                logger.info("  %-16s → %d alerts", name, len(result))
                all_alerts.append(result)
            else:
                logger.info("  %-16s → 0 alerts", name)
        except Exception as e:
            logger.error("  Rule %s failed: %s", name, e)

    if not all_alerts:
        logger.warning("No alerts generated by any rule.")
        return pd.DataFrame()

    alerts = pd.concat(all_alerts, ignore_index=True)
    logger.info("Total raw alerts: %d", len(alerts))
    return alerts


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    data_path = os.path.join("data", "raw", "HI-Small_Trans.csv")
    if not os.path.exists(data_path):
        logger.error("Data not found at %s. Download IBM AMLworld from Kaggle.", data_path)
        sys.exit(1)

    txns = pd.read_csv(data_path)

    # Normalise column names to our schema
    txns = txns.rename(columns={
        "Transaction ID":   "tx_id",
        "Account":          "account_id",
        "Account.1":        "counterparty_id",
        "Amount Received":  "amount",
        "Timestamp":        "timestamp",
    })
    txns["tx_type"] = "debit"  # simplification for demo; real pipeline handles both

    alerts = run_all_rules(txns)
    out_path = os.path.join("data", "processed", "raw_alerts.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    alerts.to_csv(out_path, index=False)
    logger.info("Alerts saved to %s", out_path)
