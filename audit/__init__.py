"""TrustLedger audit engine. Every number shown to users is computed here, in Python."""
from __future__ import annotations

SEVERITY_ORDER = {"High": 3, "Medium": 2, "Low": 1}


def rs(x: float) -> str:
    """Format a number as Pakistani rupees."""
    try:
        return f"Rs. {x:,.0f}"
    except (TypeError, ValueError):
        return f"Rs. {x}"


def make_flag(rule: str, section: str, severity: str, title: str, detail: str,
              source: str = "outgoing", row_ids: list[str] | None = None,
              amount: float = 0.0, metrics: dict | None = None) -> dict:
    """One audit finding. `detail` is a plain-English, template-generated explanation
    built only from computed numbers (used directly when no LLM is configured)."""
    return {
        "rule": rule,
        "section": section,
        "severity": severity,
        "title": title,
        "detail": detail,
        "source": source,
        "row_ids": list(row_ids or []),
        "amount": float(amount),
        "metrics": metrics or {},
    }
