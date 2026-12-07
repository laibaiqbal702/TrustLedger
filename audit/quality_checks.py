"""A. Data quality checks: loading, missing fields, invalid values, duplicates, balance reconciliation."""
from __future__ import annotations

import pandas as pd

from audit import make_flag, rs

INCOMING_COLS = ["date", "donor_id", "donor_name", "amount", "payment_method", "campaign", "reference_no"]
OUTGOING_COLS = ["date", "payee_id", "payee_name", "amount", "category", "purpose", "receipt_no", "approved_by"]

ALIASES = {
    "campaign/purpose": "campaign", "campaign_purpose": "campaign", "purpose_campaign": "campaign",
    "ref_no": "reference_no", "reference": "reference_no", "reference_number": "reference_no",
    "receipt": "receipt_no", "receipt_number": "receipt_no", "approver": "approved_by",
    "payment_date": "date", "transaction_date": "date", "amount_rs": "amount", "amount_(rs)": "amount",
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = []
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "_")
        cols.append(ALIASES.get(key, key))
    df.columns = cols
    return df


def load_ledger(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Normalise an uploaded incoming/outgoing table.

    Adds: row_id (IN-001 / OUT-001), date_parsed (NaT when invalid), amount_num (NaN when not numeric).
    Original text values are kept so exact rows can be shown back to the user.
    """
    expected = INCOMING_COLS if kind == "incoming" else OUTGOING_COLS
    df = _normalise_columns(df)
    for c in expected:
        if c not in df.columns:
            df[c] = ""
    df = df[expected + [c for c in df.columns if c not in expected]].copy()
    for c in expected:
        if c != "amount":
            df[c] = df[c].fillna("").astype(str).str.strip()
    prefix = "IN" if kind == "incoming" else "OUT"
    df.insert(0, "row_id", [f"{prefix}-{i + 1:03d}" for i in range(len(df))])
    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", dayfirst=False)
    amt = df["amount"].astype(str).str.replace(",", "", regex=False).str.replace("Rs.", "", regex=False).str.strip()
    df["amount_num"] = pd.to_numeric(amt, errors="coerce")
    return df


def check_missing(df: pd.DataFrame, kind: str) -> list[dict]:
    flags = []
    required = (["purpose", "receipt_no", "approved_by", "payee_name", "category"] if kind == "outgoing"
                else ["donor_name", "reference_no", "payment_method"])
    labels = {"purpose": "purpose", "receipt_no": "receipt number", "approved_by": "approver",
              "payee_name": "payee name", "category": "category", "donor_name": "donor name",
              "reference_no": "reference number", "payment_method": "payment method"}
    for col in required:
        blank = df[df[col].astype(str).str.strip().isin(["", "nan", "None"])]
        if blank.empty:
            continue
        sev = "High" if col in ("receipt_no", "approved_by") else "Medium"
        # Payments backed by proof (e.g. a transfer screenshot in a `proof` column) are
        # still noted, but at Low severity: the money trail is documented, only sign-off is missing.
        if sev == "High" and kind == "outgoing" and "proof" in df.columns:
            has_proof = ~df.loc[blank.index, "proof"].fillna("").astype(str).str.strip().isin(["", "nan", "None"])
            proven = blank[has_proof]
            if not proven.empty:
                ptotal = proven["amount_num"].fillna(0).sum()
                flags.append(make_flag(
                    f"missing_{col}_with_proof", "Data quality", "Low",
                    f"No {labels[col]} recorded, proof on file ({len(proven)} row{'s' if len(proven) > 1 else ''})",
                    f"{len(proven)} {kind} record(s) worth {rs(ptotal)} have no {labels[col]}, but each has "
                    f"payment proof (e.g. a transfer screenshot). Record who signed off on these payments.",
                    kind, proven["row_id"].tolist(), ptotal, {"count": int(len(proven))}))
            blank = blank[~has_proof]
            if blank.empty:
                continue
        total = blank["amount_num"].fillna(0).sum()
        names = ", ".join(blank.get("payee_name", blank.get("donor_name", pd.Series(dtype=str))).astype(str).head(3))
        flags.append(make_flag(
            f"missing_{col}", "Data quality", sev,
            f"Missing {labels[col]} ({len(blank)} row{'s' if len(blank) > 1 else ''})",
            f"{len(blank)} {kind} record(s) worth {rs(total)} have no {labels[col]} "
            f"(e.g. {names}). Payments without a {labels[col]} cannot be verified.",
            kind, blank["row_id"].tolist(), total, {"count": int(len(blank))}))
    return flags


def check_invalid_values(df: pd.DataFrame, kind: str, period: tuple | None = None) -> list[dict]:
    flags = []
    bad_date = df[df["date_parsed"].isna()]
    if not bad_date.empty:
        flags.append(make_flag(
            "invalid_date", "Data quality", "Medium", f"Invalid dates ({len(bad_date)})",
            f"{len(bad_date)} {kind} record(s) have a date that does not exist or cannot be read "
            f"({', '.join(bad_date['date'].astype(str).head(3))}).",
            kind, bad_date["row_id"].tolist(), bad_date["amount_num"].fillna(0).sum()))
    bad_amt = df[df["amount_num"].isna() | (df["amount_num"] <= 0)]
    if not bad_amt.empty:
        flags.append(make_flag(
            "invalid_amount", "Data quality", "Medium", f"Zero, negative or non-numeric amounts ({len(bad_amt)})",
            f"{len(bad_amt)} {kind} record(s) have an amount of zero, below zero, or not a number.",
            kind, bad_amt["row_id"].tolist(), 0))
    if period is not None:
        start, end = period
        out = df[df["date_parsed"].notna() & ((df["date_parsed"] < start) | (df["date_parsed"] > end))]
        if not out.empty:
            flags.append(make_flag(
                "date_out_of_period", "Data quality", "Low", f"Dates outside the audit month ({len(out)})",
                f"{len(out)} {kind} record(s) are dated outside the month being audited.",
                kind, out["row_id"].tolist(), out["amount_num"].fillna(0).sum()))
    return flags


def check_duplicates(df: pd.DataFrame, kind: str) -> list[dict]:
    flags = []
    party = "payee_name" if kind == "outgoing" else "donor_name"
    ref = "receipt_no" if kind == "outgoing" else "reference_no"
    key = [party, "amount_num", "date"]
    dup_mask = df.duplicated(subset=key, keep=False)
    if dup_mask.any():
        dups = df[dup_mask]
        extra = df[df.duplicated(subset=key, keep="first")]
        groups = dups.groupby(key, dropna=False).size()
        first = groups.index[0]
        flags.append(make_flag(
            "duplicate_rows", "Data quality", "High" if kind == "outgoing" else "Medium",
            f"Duplicate {'payments' if kind == 'outgoing' else 'donations'} ({len(extra)} extra)",
            f"{len(groups)} group(s) of identical {kind} records (same {party.replace('_', ' ')}, amount and date). "
            f"For example {first[0]} for {rs(first[1])} on {first[2]} appears {groups.iloc[0]} times. "
            f"Possible double {'payment' if kind == 'outgoing' else 'entry'} of {rs(extra['amount_num'].sum())}.",
            kind, dups["row_id"].tolist(), extra["amount_num"].sum(), {"extra_rows": int(len(extra))}))
    # same reference / receipt number used on different records
    nonblank = df[~df[ref].isin(["", "nan"])]
    ref_dup = nonblank[nonblank.duplicated(subset=[ref], keep=False) & ~nonblank.duplicated(subset=key + [ref], keep=False)]
    if not ref_dup.empty:
        refs = ref_dup[ref].unique()
        flags.append(make_flag(
            f"duplicate_{ref}", "Data quality", "High" if kind == "outgoing" else "Medium",
            f"Reused {'receipt' if kind == 'outgoing' else 'reference'} numbers ({len(refs)})",
            f"{'Receipt' if kind == 'outgoing' else 'Reference'} number(s) {', '.join(refs[:3])} appear on "
            f"{len(ref_dup)} different {kind} records. One document should support one transaction only.",
            kind, ref_dup["row_id"].tolist(), ref_dup["amount_num"].sum(), {"refs": list(map(str, refs))}))
    return flags


def reconcile_balance(incoming: pd.DataFrame, outgoing: pd.DataFrame, opening: float | None,
                      reported_closing: float | None, previous_closing: float | None,
                      tolerance: float = 1.0) -> tuple[dict, list[dict]]:
    total_in = float(incoming["amount_num"].fillna(0).clip(lower=0).sum())
    total_out = float(outgoing["amount_num"].fillna(0).clip(lower=0).sum())
    result = {"opening": opening, "total_in": total_in, "total_out": total_out,
              "expected_closing": None, "reported_closing": reported_closing, "difference": None,
              "previous_closing": previous_closing, "opening_difference": None}
    flags = []
    if opening is not None:
        expected = opening + total_in - total_out
        result["expected_closing"] = expected
        if reported_closing is not None:
            diff = reported_closing - expected
            result["difference"] = diff
            if abs(diff) > tolerance:
                flags.append(make_flag(
                    "balance_mismatch", "Balance reconciliation", "High",
                    f"Closing balance does not reconcile ({rs(abs(diff))} gap)",
                    f"Opening {rs(opening)} + donations {rs(total_in)} - expenses {rs(total_out)} = {rs(expected)}, "
                    f"but the reported closing balance is {rs(reported_closing)}. "
                    f"The books show {rs(abs(diff))} {'more' if diff > 0 else 'less'} than the records support.",
                    "summary", [], abs(diff), {"difference": diff}))
        if previous_closing is not None:
            od = opening - previous_closing
            result["opening_difference"] = od
            if abs(od) > tolerance:
                flags.append(make_flag(
                    "opening_mismatch", "Balance reconciliation", "High",
                    f"Opening balance differs from last month's closing ({rs(abs(od))})",
                    f"This month opens at {rs(opening)} but last month closed at {rs(previous_closing)}.",
                    "summary", [], abs(od), {"difference": od}))
    return result, flags


def run_quality_checks(incoming: pd.DataFrame, outgoing: pd.DataFrame, period: tuple | None = None) -> list[dict]:
    flags = []
    for df, kind in ((outgoing, "outgoing"), (incoming, "incoming")):
        flags += check_missing(df, kind)
        flags += check_invalid_values(df, kind, period)
        flags += check_duplicates(df, kind)
    return flags
