"""
feature_engineering.py
-----------------------
Builds the feature matrix fed into the ML triage model.

Two feature families:
  A. Behavioural features  — per-account rolling statistics
  B. Graph-network features — structural position in transaction graph

The key insight: raw alert flags from the rule engine are weak signals.
Combining them with rich behavioural context and graph topology lets the
triage model distinguish genuine risk from coincidental rule triggers.
"""

import pandas as pd
import numpy as np
import networkx as nx
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


# ── A. Behavioural Features ───────────────────────────────────────────────────

ROLLING_WINDOWS = ["1h", "24h", "7d"]


def compute_behavioural_features(
    txns: pd.DataFrame,
    alerts: pd.DataFrame,
) -> pd.DataFrame:
    """
    For each alert, compute rolling behavioural statistics around the
    alert_timestamp for the flagged account_id.

    Returns a DataFrame indexed by alert row with feature columns.
    """
    txns = txns.copy()
    txns["timestamp"] = pd.to_datetime(txns["timestamp"])
    alerts = alerts.copy()
    alerts["alert_timestamp"] = pd.to_datetime(alerts["alert_timestamp"])

    feature_rows = []

    for _, alert in alerts.iterrows():
        acct    = alert["account_id"]
        ts      = alert["alert_timestamp"]
        acct_tx = txns[txns["account_id"] == acct].set_index("timestamp").sort_index()

        row = {"account_id": acct, "alert_timestamp": ts}

        for window in ROLLING_WINDOWS:
            w = pd.Timedelta(window)
            window_tx = acct_tx.loc[ts - w: ts]

            key = window.replace("h", "h").replace("d", "d")

            # Volume
            row[f"tx_count_{key}"]      = len(window_tx)
            row[f"tx_amount_sum_{key}"] = window_tx["amount"].sum() if len(window_tx) else 0.0
            row[f"tx_amount_mean_{key}"]= window_tx["amount"].mean() if len(window_tx) else 0.0
            row[f"tx_amount_std_{key}"] = window_tx["amount"].std()  if len(window_tx) > 1 else 0.0
            row[f"tx_amount_max_{key}"] = window_tx["amount"].max()  if len(window_tx) else 0.0

            # Counterparty diversity
            row[f"unique_counterparties_{key}"] = (
                window_tx["counterparty_id"].nunique() if len(window_tx) else 0
            )

            # Structuring score: fraction of txns in (8500, 10000) band
            if len(window_tx):
                in_band = window_tx[
                    (window_tx["amount"] >= 8_500) & (window_tx["amount"] < 10_000)
                ]
                row[f"structuring_score_{key}"] = len(in_band) / len(window_tx)
            else:
                row[f"structuring_score_{key}"] = 0.0

            # Round-number bias: fraction with amount ending in 000
            if len(window_tx):
                round_amounts = (window_tx["amount"] % 1000 == 0).sum()
                row[f"round_amount_frac_{key}"] = round_amounts / len(window_tx)
            else:
                row[f"round_amount_frac_{key}"] = 0.0

        # Time-of-day features (off-hours activity is a risk signal)
        row["hour_of_day"]       = ts.hour
        row["is_weekend"]        = int(ts.dayofweek >= 5)
        row["is_off_hours"]      = int(ts.hour < 6 or ts.hour >= 22)

        # Rule context
        row["rule_score"]        = alert.get("rule_score", 0.5)
        row["alert_type"]        = alert.get("alert_type", "UNKNOWN")

        feature_rows.append(row)

    features_df = pd.DataFrame(feature_rows)

    # One-hot encode alert_type
    features_df = pd.get_dummies(features_df, columns=["alert_type"], prefix="rule")

    logger.info("Behavioural features: %d rows × %d cols", *features_df.shape)
    return features_df


# ── B. Graph-Network Features ─────────────────────────────────────────────────

def build_transaction_graph(txns: pd.DataFrame) -> nx.DiGraph:
    """
    Build a directed weighted graph from transaction data.
    Nodes = accounts. Edges = transactions (weighted by total amount).
    """
    G = nx.DiGraph()
    for _, row in txns.iterrows():
        src = row["account_id"]
        dst = row["counterparty_id"]
        amt = row["amount"]
        if G.has_edge(src, dst):
            G[src][dst]["weight"] += amt
            G[src][dst]["count"]  += 1
        else:
            G.add_edge(src, dst, weight=amt, count=1)
    logger.info(
        "Transaction graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges()
    )
    return G


def compute_graph_features(
    alerts: pd.DataFrame,
    G: nx.DiGraph,
    known_fraudsters: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    For each alert account, extract structural graph features.

    Features:
      - in_degree, out_degree
      - in_weight, out_weight     (total received / sent)
      - degree_ratio              (out / (in + out + eps))
      - clustering_coeff          (undirected approximation)
      - pagerank                  (normalised)
      - hits_hub, hits_authority
      - dist_to_fraudster         (if known_fraudsters provided)
    """
    # Pre-compute expensive centrality measures once
    logger.info("Computing PageRank...")
    pagerank = nx.pagerank(G, weight="weight")

    logger.info("Computing HITS...")
    try:
        hits_hub, hits_auth = nx.hits(G, max_iter=100)
    except nx.PowerIterationFailedConvergence:
        logger.warning("HITS did not converge; defaulting to 0.")
        hits_hub  = {n: 0.0 for n in G.nodes()}
        hits_auth = {n: 0.0 for n in G.nodes()}

    logger.info("Computing clustering coefficients...")
    G_undirected = G.to_undirected()
    clustering   = nx.clustering(G_undirected)

    # Shortest distances to known fraudsters (optional)
    fraud_dists: dict = {}
    if known_fraudsters:
        logger.info("Computing distances to %d known fraudsters...", len(known_fraudsters))
        for fraudster in known_fraudsters:
            if fraudster in G:
                lengths = nx.single_source_shortest_path_length(G, fraudster, cutoff=4)
                for node, dist in lengths.items():
                    if node not in fraud_dists or fraud_dists[node] > dist:
                        fraud_dists[node] = dist

    rows = []
    for _, alert in alerts.iterrows():
        acct = alert["account_id"]
        row  = {"account_id": acct, "alert_timestamp": alert["alert_timestamp"]}

        in_deg  = G.in_degree(acct)  if acct in G else 0
        out_deg = G.out_degree(acct) if acct in G else 0
        in_w    = sum(d["weight"] for _, _, d in G.in_edges(acct, data=True))  if acct in G else 0.0
        out_w   = sum(d["weight"] for _, _, d in G.out_edges(acct, data=True)) if acct in G else 0.0

        row["in_degree"]       = in_deg
        row["out_degree"]      = out_deg
        row["degree_ratio"]    = out_deg / (in_deg + out_deg + 1e-9)
        row["in_weight"]       = in_w
        row["out_weight"]      = out_w
        row["weight_ratio"]    = out_w / (in_w + out_w + 1e-9)
        row["clustering_coeff"]= clustering.get(acct, 0.0)
        row["pagerank"]        = pagerank.get(acct, 0.0)
        row["hits_hub"]        = hits_hub.get(acct, 0.0)
        row["hits_authority"]  = hits_auth.get(acct, 0.0)
        row["dist_to_fraudster"]= fraud_dists.get(acct, 99)  # 99 = no path found

        rows.append(row)

    graph_features = pd.DataFrame(rows)
    logger.info("Graph features: %d rows × %d cols", *graph_features.shape)
    return graph_features


# ── Merge & finalise ──────────────────────────────────────────────────────────

def build_feature_matrix(
    txns: pd.DataFrame,
    alerts: pd.DataFrame,
    labels: Optional[pd.Series] = None,
    known_fraudsters: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Full feature matrix = behavioural + graph features, merged on
    (account_id, alert_timestamp).

    If labels (pd.Series aligned with alerts) is provided, appends
    an 'is_laundering' target column.
    """
    logger.info("Building feature matrix for %d alerts...", len(alerts))

    behav  = compute_behavioural_features(txns, alerts)
    G      = build_transaction_graph(txns)
    graph  = compute_graph_features(alerts, G, known_fraudsters)

    features = behav.merge(graph, on=["account_id", "alert_timestamp"], how="left")

    if labels is not None:
        features["is_laundering"] = labels.values

    # Drop ID columns before returning (keep for reference)
    logger.info("Final feature matrix: %d rows × %d cols", *features.shape)
    return features


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os, sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    txns_path   = os.path.join("data", "raw",       "HI-Small_Trans.csv")
    alerts_path = os.path.join("data", "processed", "raw_alerts.csv")

    if not os.path.exists(txns_path) or not os.path.exists(alerts_path):
        logger.error("Missing input files. Run rule_engine.py first.")
        sys.exit(1)

    txns   = pd.read_csv(txns_path).rename(columns={
        "Transaction ID": "tx_id",
        "Account":        "account_id",
        "Account.1":      "counterparty_id",
        "Amount Received":"amount",
        "Timestamp":      "timestamp",
    })
    txns["tx_type"] = "debit"

    alerts = pd.read_csv(alerts_path)

    features = build_feature_matrix(txns, alerts)

    out_path = os.path.join("data", "processed", "features.csv")
    features.to_csv(out_path, index=False)
    logger.info("Features saved to %s", out_path)
