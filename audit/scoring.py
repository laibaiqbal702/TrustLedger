"""D. Risk scoring and the full audit pipeline."""
from __future__ import annotations

import pandas as pd

from audit import SEVERITY_ORDER, rs
from audit.anomaly import amount_anomalies, month_over_month, payee_clusters
from audit.benford import benford_test
from audit.fraud_rules import DEFAULTS, run_fraud_rules
from audit.quality_checks import load_ledger, reconcile_balance, run_quality_checks

PENALTY = {"High": 10.0, "Medium": 5.0, "Low": 2.0}
SECTION_CAP = {"Data quality": 20, "Fraud pattern": 25, "Statistical anomaly": 20, "Balance reconciliation": 15}

RECOMMENDATIONS = {
    "structuring": "Require a second approver for any payee who receives more than the approval limit in 7 days, not just per payment.",
    "frequent_payee": "Ask the payee for a consolidated monthly invoice and check delivery notes for each payment.",
    "round_numbers": "Ask for itemised invoices for round-number payments before releasing funds.",
    "weekend_payments": "Restrict payment release on holidays, or require documented emergency approval.",
    "single_approver": "Rotate approval duties and enforce two signatures above a threshold.",
    "admin_ratio": "Review admin and overhead spending against the budget; publish the programme vs admin split to donors.",
    "category_mismatch": "Spend restricted funds only on their declared purpose; reclassify or reverse misbooked payments.",
    "amount_anomaly": "Match the unusually large payment to the vendor's invoice and contract; recover any overpayment.",
    "mom_jump": "Get a written explanation for the spending jump from the programme lead.",
    "benford": "Sample the flagged payments and verify each against original invoices and bank statements.",
    "balance_mismatch": "Reconcile the cash book with the bank statement line by line and explain the gap.",
    "opening_mismatch": "Carry forward the exact closing balance of the previous month as the opening balance.",
    "duplicate_rows": "Reverse or recover duplicate payments and block identical entries in the ledger.",
    "duplicate_receipt_no": "Keep a register of used receipt numbers; one receipt can support one payment only.",
    "duplicate_reference_no": "Make donation reference numbers unique and system-generated.",
    "missing_receipt_no": "No receipt, no payment: collect missing receipts or treat the payments as unverified.",
    "missing_approved_by_with_proof": "Proof of transfer is on file; add the name of whoever approved each payment.",
    "missing_approved_by": "Every payment needs a named approver; get retrospective sign-off and investigate.",
    "missing_purpose": "Record a purpose for every payment so donors can see what it achieved.",
    "invalid_date": "Correct impossible dates against the bank statement.",
    "invalid_amount": "Remove or correct zero and negative amounts.",
    "date_out_of_period": "Post transactions to the month they belong to.",
}


def compute_score(flags: list[dict]) -> tuple[int, pd.DataFrame]:
    rows = []
    for f in flags:
        rows.append({"section": f["section"], "severity": f["severity"], "penalty": PENALTY[f["severity"]]})
    df = pd.DataFrame(rows, columns=["section", "severity", "penalty"])
    if df.empty:
        return 100, pd.DataFrame(columns=["section", "raw_penalty", "applied_penalty"])
    by = df.groupby("section")["penalty"].sum().rename("raw_penalty").to_frame()
    by["applied_penalty"] = [min(v, SECTION_CAP.get(s, 30)) for s, v in by["raw_penalty"].items()]
    score = max(0, round(100 - by["applied_penalty"].sum()))
    return int(score), by.reset_index()


def grade(score: int) -> tuple[str, str]:
    if score >= 85:
        return "Low risk", "green"
    if score >= 65:
        return "Moderate risk", "orange"
    return "High risk", "red"


def annotate_rows(df: pd.DataFrame, flags: list[dict], source: str) -> pd.DataFrame:
    """Add flag columns to each row for the flagged CSV export."""
    df = df.copy()
    titles = {rid: [] for rid in df["row_id"]}
    sev = {rid: 0 for rid in df["row_id"]}
    for f in flags:
        if f["source"] != source:
            continue
        for rid in f["row_ids"]:
            if rid in titles:
                titles[rid].append(f"[{f['severity']}] {f['title']}")
                sev[rid] = max(sev[rid], SEVERITY_ORDER[f["severity"]])
    inv = {v: k for k, v in SEVERITY_ORDER.items()}
    df["flag_count"] = df["row_id"].map(lambda r: len(titles[r]))
    df["max_severity"] = df["row_id"].map(lambda r: inv.get(sev[r], ""))
    df["flags"] = df["row_id"].map(lambda r: " | ".join(titles[r]))
    return df


def clean_ledger(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Cleaned export: drop exact duplicates, invalid dates and non-positive amounts; standard formats."""
    party = "payee_name" if kind == "outgoing" else "donor_name"
    c = df.drop_duplicates(subset=[party, "amount_num", "date"], keep="first")
    c = c[c["date_parsed"].notna() & c["amount_num"].notna() & (c["amount_num"] > 0)].copy()
    c["date"] = c["date_parsed"].dt.strftime("%Y-%m-%d")
    c["amount"] = c["amount_num"].round(2)
    return c.drop(columns=["date_parsed", "amount_num"])


def run_audit(incoming_raw: pd.DataFrame, outgoing_raw: pd.DataFrame,
              history_outgoing_raw: pd.DataFrame | None = None,
              opening: float | None = None, reported_closing: float | None = None,
              previous_closing: float | None = None, cfg: dict | None = None,
              period_label: str = "") -> dict:
    cfg = {**DEFAULTS, **(cfg or {})}
    inc = load_ledger(incoming_raw, "incoming")
    out = load_ledger(outgoing_raw, "outgoing")
    hist = load_ledger(history_outgoing_raw, "outgoing") if history_outgoing_raw is not None else None
    if hist is not None:
        hist = hist[hist["date_parsed"].notna()]

    # audit month = most common month in the outgoing file
    period = None
    months = out["date_parsed"].dropna().dt.to_period("M")
    if len(months):
        m = months.mode().iloc[0]
        period = (m.start_time, m.end_time)
        period_label = period_label or m.strftime("%B %Y")

    flags = run_quality_checks(inc, out, period)
    balance, bflags = reconcile_balance(inc, out, opening, reported_closing, previous_closing)
    flags += bflags
    flags += run_fraud_rules(out, hist, cfg)
    anomaly_table, aflags = amount_anomalies(out, hist)
    flags += aflags
    mom_table, mflags = month_over_month(out, hist)
    flags += mflags
    benford, bf_flags = benford_test(out[out["amount_num"] > 0], "outgoing")
    flags += bf_flags
    clusters = payee_clusters(out)

    flags.sort(key=lambda f: (-SEVERITY_ORDER[f["severity"]], -f["amount"]))
    for i, f in enumerate(flags, 1):
        f["id"] = f"F{i:02d}"
        f["recommendation"] = RECOMMENDATIONS.get(f["rule"], "Review the listed records with supporting documents.")
    score, breakdown = compute_score(flags)
    label, color = grade(score)

    vo = out[out["amount_num"] > 0]
    vi = inc[inc["amount_num"] > 0]
    summary = {
        "period": period_label,
        "total_incoming": float(vi["amount_num"].sum()),
        "total_outgoing": float(vo["amount_num"].sum()),
        "net": float(vi["amount_num"].sum() - vo["amount_num"].sum()),
        "n_incoming": int(len(inc)), "n_outgoing": int(len(out)),
        "n_donors": int(inc["donor_name"].nunique()), "n_payees": int(out["payee_name"].nunique()),
        "score": score, "risk_label": label, "risk_color": color,
        "n_flags": len(flags),
        "n_high": sum(f["severity"] == "High" for f in flags),
        "n_medium": sum(f["severity"] == "Medium" for f in flags),
        "n_low": sum(f["severity"] == "Low" for f in flags),
        "amount_flagged": float(vo[vo["row_id"].isin({r for f in flags for r in f["row_ids"]})]["amount_num"].sum()),
        "approval_limit": cfg["approval_limit"],
    }
    by_category = vo.groupby("category")["amount_num"].sum().sort_values(ascending=False)
    top_payees = vo.groupby("payee_name")["amount_num"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    top_donors = vi.groupby("donor_name")["amount_num"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    by_campaign = vi.groupby("campaign")["amount_num"].sum().sort_values(ascending=False)

    return {
        "summary": summary, "balance": balance, "flags": flags, "score_breakdown": breakdown,
        "incoming": inc, "outgoing": out, "history": hist,
        "by_category": by_category, "top_payees": top_payees, "top_donors": top_donors,
        "by_campaign": by_campaign, "benford": benford, "anomaly_table": anomaly_table,
        "mom_table": mom_table, "clusters": clusters,
        "flagged_outgoing": annotate_rows(out, flags, "outgoing"),
        "flagged_incoming": annotate_rows(inc, flags, "incoming"),
        "clean_outgoing": clean_ledger(out, "outgoing"),
        "clean_incoming": clean_ledger(inc, "incoming"),
        "config": cfg,
    }


def results_for_llm(res: dict, max_flags: int = 40) -> dict:
    """Compact, JSON-safe view of the computed results. This is the ONLY data the LLM sees."""
    s = res["summary"]
    b = res["balance"]
    return {
        "period": s["period"],
        "trust_score": s["score"], "risk_label": s["risk_label"],
        "how_score_works": "Starts at 100. Each finding deducts High 10, Medium 5, Low 2 points; deductions are "
                           "capped per section (Data quality 20, Fraud pattern 25, Statistical anomaly 20, "
                           "Balance reconciliation 15), so the lowest possible score is 20.",
        "score_deductions_by_section": res["score_breakdown"].to_dict("records"),
        "totals": {"incoming_rs": s["total_incoming"], "outgoing_rs": s["total_outgoing"], "net_rs": s["net"],
                   "donations": s["n_incoming"], "payments": s["n_outgoing"],
                   "unique_donors": s["n_donors"], "unique_payees": s["n_payees"]},
        "balance_reconciliation": {k: v for k, v in b.items()},
        "flag_counts": {"high": s["n_high"], "medium": s["n_medium"], "low": s["n_low"]},
        "spending_by_category_rs": {k: float(v) for k, v in res["by_category"].items()},
        "top_payees": [{"payee": k, "total_rs": float(r["sum"]), "payments": int(r["count"])}
                       for k, r in res["top_payees"].head(10).iterrows()],
        "top_donors": [{"donor": k, "total_rs": float(r["sum"]), "donations": int(r["count"])}
                       for k, r in res["top_donors"].head(10).iterrows()],
        "donations_by_campaign_rs": {k: float(v) for k, v in res["by_campaign"].items()},
        "approvals_by_person_rs": {k: float(v) for k, v in res["outgoing"][res["outgoing"]["amount_num"] > 0]
                                   .groupby("approved_by")["amount_num"].sum().items()},
        "benford": {"n": res["benford"]["n"], "p_value": res["benford"]["p_value"],
                    "mad": res["benford"]["mad"], "conformity": res["benford"]["conformity"]},
        "findings": [{"id": f["id"], "severity": f["severity"], "section": f["section"], "title": f["title"],
                      "detail": f["detail"], "amount_rs": f["amount"], "rows": f["row_ids"][:15],
                      "recommendation": f["recommendation"]} for f in res["flags"][:max_flags]],
    }
