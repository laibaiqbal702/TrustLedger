"""C. Machine learning / statistics: amount anomalies per category, month-over-month jumps, payee clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from audit import make_flag, rs


def _valid(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["amount_num"].notna() & (df["amount_num"] > 0)]


def amount_anomalies(out: pd.DataFrame, history: pd.DataFrame | None = None,
                     z_limit: float = 3.5, ratio_limit: float = 3.0) -> tuple[pd.DataFrame, list[dict]]:
    """Per-category robust z-score on log(amount) (median/MAD), using history as the baseline when given,
    combined with an Isolation Forest score across all payments.

    A payment is flagged when it is a robust outlier for its category AND at least `ratio_limit` times
    the category median (so tiny categories with low spread don't produce noise)."""
    cur = _valid(out).copy()
    base = pd.concat([_valid(history), cur]) if history is not None and not history.empty else cur
    cur["log_amt"] = np.log(cur["amount_num"])
    base = base.assign(log_amt=np.log(base["amount_num"]))
    stats_ = base.groupby("category")["log_amt"].agg(
        median="median", mad=lambda s: np.median(np.abs(s - s.median())), n="size")
    stats_["mad"] = stats_["mad"].replace(0, np.nan).fillna(0.25).clip(lower=0.15)
    cur = cur.join(stats_, on="category")
    cur["robust_z"] = 0.6745 * (cur["log_amt"] - cur["median"]) / cur["mad"]
    cur["x_median"] = cur["amount_num"] / np.exp(cur["median"])

    # Isolation Forest on [log amount, robust z] - a model-based second opinion
    if len(cur) >= 15:
        feats = StandardScaler().fit_transform(cur[["log_amt", "robust_z"]].fillna(0))
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit(feats)
        cur["iforest_score"] = -iso.score_samples(feats)  # higher = more anomalous
    else:
        cur["iforest_score"] = np.nan

    hits = cur[(cur["robust_z"] > z_limit) & (cur["x_median"] >= ratio_limit) & (cur["n"] >= 3)]
    flags = []
    for _, r in hits.iterrows():
        typical = float(np.exp(r["median"]))
        sev = "High" if r["x_median"] >= 8 else "Medium"
        flags.append(make_flag(
            "amount_anomaly", "Statistical anomaly", sev,
            f"Unusually large payment to {r['payee_name']}",
            f"{rs(r['amount_num'])} paid to {r['payee_name']} on {r['date']} for '{r['purpose'] or 'no purpose'}' "
            f"is {r['x_median']:.1f}x the typical {r['category']} payment of {rs(typical)} "
            f"(robust z-score {r['robust_z']:.1f}). Check whether the vendor was overpaid.",
            "outgoing", [r["row_id"]], r["amount_num"],
            {"x_median": float(r["x_median"]), "robust_z": float(r["robust_z"]),
             "iforest_score": float(r["iforest_score"]) if pd.notna(r["iforest_score"]) else None}))
    scored = cur[["row_id", "payee_name", "category", "amount_num", "robust_z", "x_median", "iforest_score"]]
    return scored, flags


def month_over_month(out: pd.DataFrame, history: pd.DataFrame | None,
                     jump_limit: float = 1.5, min_increase: float = 50000) -> tuple[pd.DataFrame, list[dict]]:
    """Compare this month's spend per category with the average of previous months."""
    cur = _valid(out).groupby("category")["amount_num"].sum().rename("this_month")
    if history is None or history.empty:
        return cur.to_frame().assign(history_avg=np.nan, change_pct=np.nan).reset_index(), []
    h = _valid(history).copy()
    h["month"] = h["date_parsed"].dt.to_period("M")
    n_months = max(h["month"].nunique(), 1)
    avg = (h.groupby("category")["amount_num"].sum() / n_months).rename("history_avg")
    table = pd.concat([cur, avg], axis=1).fillna(0)
    table["change_pct"] = np.where(table["history_avg"] > 0, table["this_month"] / table["history_avg"] - 1, np.nan)
    flags = []
    for cat, r in table.iterrows():
        inc = r["this_month"] - r["history_avg"]
        if r["history_avg"] > 0 and r["this_month"] >= jump_limit * r["history_avg"] and inc >= min_increase:
            rows = out[(out["category"] == cat)]["row_id"].tolist()
            flags.append(make_flag(
                "mom_jump", "Statistical anomaly", "High" if r["this_month"] >= 3 * r["history_avg"] else "Medium",
                f"{cat} spending jumped {r['change_pct']:.0%}",
                f"{cat} spending this month is {rs(r['this_month'])} against a historical monthly average of "
                f"{rs(r['history_avg'])}, an increase of {rs(inc)} ({r['change_pct']:.0%}).",
                "outgoing", rows, inc, {"category": cat, "change_pct": float(r["change_pct"])}))
    return table.reset_index().rename(columns={"index": "category"}), flags


def payee_clusters(out: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Optional: group payees by behaviour (count, average size, share of near-round amounts).
    Small clusters of payees that behave unlike everyone else are worth a look."""
    v = _valid(out)
    feats = v.groupby("payee_name").agg(
        payments=("amount_num", "size"), total=("amount_num", "sum"), avg=("amount_num", "mean"),
        round_share=("amount_num", lambda s: float((s % 1000 == 0).mean())))
    if len(feats) < k + 1:
        return feats.assign(cluster=0).reset_index()
    X = StandardScaler().fit_transform(np.column_stack([np.log1p(feats["payments"]), np.log1p(feats["avg"]),
                                                        feats["round_share"]]))
    feats["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    sizes = feats["cluster"].value_counts()
    feats["cluster_size"] = feats["cluster"].map(sizes)
    return feats.reset_index()
