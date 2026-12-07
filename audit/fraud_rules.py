"""B. Fraud and risk patterns (rule-based)."""
from __future__ import annotations

import pandas as pd

from audit import make_flag, rs

DEFAULTS = {
    "approval_limit": 50000,
    "near_limit_pct": 0.90,        # payments between 90% and 100% of the limit are "just under"
    "structuring_min_count": 3,    # this many near-limit payments to one payee ...
    "structuring_window_days": 7,  # ... inside this many days
    "frequent_payee_count": 5,     # this many payments to one payee ...
    "frequent_payee_days": 7,      # ... inside this many days
    "round_share_limit": 0.40,     # share of amounts that are multiples of 1,000
    "approver_share_limit": 0.60,  # share of spend signed off by one person
    "admin_ratio_limit": 0.15,     # admin + overhead share of total spend
    "weekend_days": [6],           # Sunday (Mon=0). Add 5 for Saturday if the office is closed then.
}
ADMIN_CATEGORIES = {"admin", "administration", "overhead", "office", "rent"}


def _valid(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["amount_num"].notna() & (df["amount_num"] > 0)]


def _window_groups(g: pd.DataFrame, days: int, min_count: int) -> list[pd.DataFrame]:
    """Return clusters of rows (sorted by date) where >= min_count fall inside `days` days."""
    g = g.dropna(subset=["date_parsed"]).sort_values("date_parsed")
    best = []
    dates = g["date_parsed"].tolist()
    used = set()
    for i in range(len(g)):
        j = i
        while j + 1 < len(g) and (dates[j + 1] - dates[i]).days < days:
            j += 1
        if j - i + 1 >= min_count and i not in used:
            best.append(g.iloc[i:j + 1])
            used.update(range(i, j + 1))
    return best


def structuring(out: pd.DataFrame, cfg: dict) -> list[dict]:
    limit = cfg["approval_limit"]
    lo = limit * cfg["near_limit_pct"]
    v = _valid(out)
    near = v[(v["amount_num"] >= lo) & (v["amount_num"] < limit)]
    flags = []
    for payee, g in near.groupby("payee_name"):
        for cl in _window_groups(g, cfg["structuring_window_days"], cfg["structuring_min_count"]):
            total = cl["amount_num"].sum()
            span = (cl["date_parsed"].max() - cl["date_parsed"].min()).days + 1
            flags.append(make_flag(
                "structuring", "Fraud pattern", "High",
                f"Possible split payments to {payee}",
                f"{rs(total)} was paid to {payee} in {len(cl)} transactions over {span} day(s), "
                f"each just below the {rs(limit)} approval limit. This pattern is consistent with "
                f"payment splitting to avoid a second approval.",
                "outgoing", cl["row_id"].tolist(), total,
                {"payee": payee, "count": int(len(cl)), "days": int(span), "limit": limit}))
    return flags


def frequent_payee(out: pd.DataFrame, cfg: dict, skip_rows: set) -> list[dict]:
    v = _valid(out)
    flags = []
    for payee, g in v.groupby("payee_name"):
        for cl in _window_groups(g, cfg["frequent_payee_days"], cfg["frequent_payee_count"]):
            if len(set(cl["row_id"]) & skip_rows) * 2 >= len(cl):
                continue
            span = (cl["date_parsed"].max() - cl["date_parsed"].min()).days + 1
            flags.append(make_flag(
                "frequent_payee", "Fraud pattern", "Medium",
                f"{payee} paid {len(cl)} times in {span} days",
                f"{payee} received {len(cl)} payments totalling {rs(cl['amount_num'].sum())} within {span} days. "
                f"Check that each payment is for a separate, genuine delivery.",
                "outgoing", cl["row_id"].tolist(), cl["amount_num"].sum(),
                {"payee": payee, "count": int(len(cl)), "days": int(span)}))
    return flags


def round_numbers(out: pd.DataFrame, cfg: dict) -> list[dict]:
    v = _valid(out)
    v = v[v["category"].str.lower() != "rent"]  # rent is legitimately round
    if len(v) < 10:
        return []
    rnd = v[(v["amount_num"] % 1000 == 0)]
    share = len(rnd) / len(v)
    if share <= cfg["round_share_limit"] and len(rnd) < 10:
        return []
    if share <= cfg["round_share_limit"]:
        # still flag a concentrated run of round payments as Low
        sev = "Low"
    else:
        sev = "Medium"
    return [make_flag(
        "round_numbers", "Fraud pattern", sev,
        f"High share of round-number payments ({share:.0%})",
        f"{len(rnd)} of {len(v)} payments ({share:.0%}) are exact multiples of Rs. 1,000. "
        f"Genuine invoices rarely come out perfectly round; estimated or invented amounts often do.",
        "outgoing", rnd["row_id"].tolist(), rnd["amount_num"].sum(), {"share": share, "count": int(len(rnd))})]


def weekend_payments(out: pd.DataFrame, cfg: dict) -> list[dict]:
    v = _valid(out).dropna(subset=["date_parsed"])
    wk = v[v["date_parsed"].dt.weekday.isin(cfg["weekend_days"])]
    if wk.empty:
        return []
    return [make_flag(
        "weekend_payments", "Fraud pattern", "Low",
        f"Payments made on the weekly holiday ({len(wk)})",
        f"{len(wk)} payment(s) worth {rs(wk['amount_num'].sum())} are dated on a day the office is normally closed. "
        f"Confirm who authorised them.",
        "outgoing", wk["row_id"].tolist(), wk["amount_num"].sum())]


def single_approver(out: pd.DataFrame, cfg: dict) -> list[dict]:
    v = _valid(out)
    v = v[~v["approved_by"].isin(["", "nan"])]
    total = v["amount_num"].sum()
    if total <= 0 or v["approved_by"].nunique() < 1:
        return []
    by = v.groupby("approved_by")["amount_num"].sum().sort_values(ascending=False)
    top, amt = by.index[0], by.iloc[0]
    share = amt / total
    if share <= cfg["approver_share_limit"]:
        return []
    rows = v[v["approved_by"] == top]
    return [make_flag(
        "single_approver", "Fraud pattern", "Medium",
        f"{top} approved {share:.0%} of all spending",
        f"{top} signed off {len(rows)} payments worth {rs(amt)}, {share:.0%} of total spending ({rs(total)}). "
        f"Concentrating approval in one person weakens the four-eyes control.",
        "outgoing", rows["row_id"].tolist(), amt, {"approver": top, "share": share})]


def admin_ratio(out: pd.DataFrame, cfg: dict) -> list[dict]:
    v = _valid(out)
    total = v["amount_num"].sum()
    if total <= 0:
        return []
    adm = v[v["category"].str.lower().isin(ADMIN_CATEGORIES)]
    ratio = adm["amount_num"].sum() / total
    if ratio <= cfg["admin_ratio_limit"]:
        return []
    return [make_flag(
        "admin_ratio", "Fraud pattern", "Medium" if ratio < cfg["admin_ratio_limit"] * 1.5 else "High",
        f"Admin and overhead costs at {ratio:.0%} of spending",
        f"Admin, office and rent costs total {rs(adm['amount_num'].sum())}, which is {ratio:.0%} of all spending "
        f"({rs(total)}). The policy limit is {cfg['admin_ratio_limit']:.0%}; donors expect most money to reach programmes.",
        "outgoing", adm["row_id"].tolist(), adm["amount_num"].sum(), {"ratio": ratio})]


def category_mismatch(out: pd.DataFrame, history: pd.DataFrame | None) -> list[dict]:
    """A payee's usual category is the most common one across history + this month.
    A payment booked under a different category is spending outside the declared category."""
    v = _valid(out)
    pool = pd.concat([history, v]) if history is not None and not history.empty else v
    usual = pool.groupby("payee_name")["category"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")
    counts = pool.groupby("payee_name").size()
    flags = []
    for _, r in v.iterrows():
        home = usual.get(r["payee_name"], "")
        if counts.get(r["payee_name"], 0) >= 3 and home and r["category"] != home:
            flags.append(make_flag(
                "category_mismatch", "Fraud pattern", "Medium",
                f"{r['payee_name']} booked under {r['category']}",
                f"{rs(r['amount_num'])} paid to {r['payee_name']} on {r['date']} is recorded as '{r['category']}' "
                f"({r['purpose'] or 'no purpose given'}), but this payee is normally a '{home}' supplier. "
                f"Money may have been spent outside the category it was raised for.",
                "outgoing", [r["row_id"]], r["amount_num"], {"usual": home, "booked": r["category"]}))
    return flags


def run_fraud_rules(out: pd.DataFrame, history: pd.DataFrame | None = None, cfg: dict | None = None) -> list[dict]:
    cfg = {**DEFAULTS, **(cfg or {})}
    flags = structuring(out, cfg)
    struct_rows = {r for f in flags for r in f["row_ids"]}
    flags += frequent_payee(out, cfg, struct_rows)
    flags += round_numbers(out, cfg)
    flags += weekend_payments(out, cfg)
    flags += single_approver(out, cfg)
    flags += admin_ratio(out, cfg)
    flags += category_mismatch(out, history)
    return flags
