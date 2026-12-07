"""LLM layer: explanation only, never decision-making.

The audit engine (Python) computes every number and every finding. This module only turns those
computed results into plain English and answers questions about them. When no Anthropic API key is
configured, or the API call fails, it falls back to template text built from the same numbers.
"""
from __future__ import annotations

import json
import os

from audit import rs
from audit.scoring import results_for_llm

MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You are TrustLedger, an assistant that explains charity audit results to trustees and donors in Pakistan.

Rules you must follow:
- The audit engine has already computed every figure and finding. They are in the JSON the user message gives you.
- Use ONLY numbers that appear in that JSON. Never calculate new totals, estimate, or invent figures, names or dates.
  If a question needs a number that is not in the JSON, say the audit results don't include it.
- Write amounts as Rs. with thousands separators, e.g. Rs. 245,000.
- Describe findings as risks or patterns that need review, not as proven fraud. Do not accuse named people.
- Be concise and plain. No jargon without a short explanation."""


def _api_key(explicit: str | None = None) -> str | None:
    return explicit or os.environ.get("ANTHROPIC_API_KEY") or None


def llm_available(api_key: str | None = None) -> bool:
    if not _api_key(api_key):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def _call_claude(user_text: str, api_key: str | None, history: list[dict] | None = None,
                 max_tokens: int = 2000) -> str | None:
    """One Messages API call. Returns None on any failure so callers can fall back to templates."""
    key = _api_key(api_key)
    if not key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key, timeout=90.0)
        messages = list(history or []) + [{"role": "user", "content": user_text}]
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=messages,
            output_config={"effort": "low"},
            # if the request is ever declined by a safety classifier, retry on a fallback model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        return text or None
    except Exception as exc:  # network, auth, rate limit... fall back to templates
        print(f"[TrustLedger] LLM call failed, using template text: {type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------- executive summary

def template_summary(res: dict) -> str:
    s = res["summary"]
    b = res["balance"]
    lines = [
        f"For {s['period']}, the charity received {rs(s['total_incoming'])} from {s['n_incoming']} donations "
        f"and spent {rs(s['total_outgoing'])} across {s['n_outgoing']} payments.",
        f"The Trust Score is {s['score']}/100 ({s['risk_label'].lower()}).",
    ]
    if s["n_flags"] == 0:
        lines.append("No data quality problems, fraud patterns or statistical anomalies were found. "
                     "The records are complete and consistent.")
    else:
        lines.append(f"The audit raised {s['n_flags']} findings: {s['n_high']} high, {s['n_medium']} medium and "
                     f"{s['n_low']} low severity, touching payments worth {rs(s['amount_flagged'])}.")
        top = [f for f in res["flags"] if f["severity"] == "High"][:3] or res["flags"][:3]
        lines.append("The most important issues are: " + "; ".join(f["title"] for f in top) + ".")
    if b.get("difference") is not None:
        if abs(b["difference"]) <= 1:
            lines.append(f"The closing balance of {rs(b['reported_closing'])} reconciles with the records.")
        else:
            lines.append(f"The reported closing balance is off by {rs(abs(b['difference']))} and must be explained.")
    return " ".join(lines)


def executive_summary(res: dict, api_key: str | None = None) -> tuple[str, bool]:
    """Returns (text, used_llm)."""
    data = json.dumps(results_for_llm(res), default=str)
    prompt = (f"Audit results JSON:\n{data}\n\nWrite an executive summary for the charity's trustees in "
              f"2 short paragraphs (max 170 words): overall picture and score, then the most serious findings "
              f"and what to do first. Plain text, no headings, no bullet points.")
    text = _call_claude(prompt, api_key, max_tokens=1500)
    return (text, True) if text else (template_summary(res), False)


# ---------------------------------------------------------------- chat

def _template_answer(q: str, res: dict) -> str:
    """Keyword-based answers from computed results, used when no LLM is available."""
    ql = q.lower()
    s = res["summary"]
    if "score" in ql or "why" in ql:
        if not res["flags"]:
            return f"The score is {s['score']} because no findings were raised this month."
        parts = [f"{r['section']}: -{r['applied_penalty']:.0f}" for _, r in res["score_breakdown"].iterrows()]
        top = "; ".join(f"{f['title']} ({f['severity']})" for f in res["flags"][:4])
        return (f"The Trust Score is {s['score']}/100. It starts at 100 and loses points for each finding "
                f"(High 10, Medium 5, Low 2, capped per section). Deductions: {', '.join(parts)}. "
                f"Biggest drivers: {top}.")
    if "payee" in ql or "vendor" in ql or "supplier" in ql or ("most" in ql and "paid" in ql):
        tp = res["top_payees"].head(3)
        items = [f"{n} ({rs(r['sum'])} in {int(r['count'])} payments)" for n, r in tp.iterrows()]
        return "Top payees this month: " + "; ".join(items) + "."
    if "donor" in ql or "donat" in ql or "gave" in ql:
        td = res["top_donors"].head(3)
        items = [f"{n} ({rs(r['sum'])} in {int(r['count'])} donations)" for n, r in td.iterrows()]
        return (f"Total donations: {rs(s['total_incoming'])} from {s['n_donors']} donors. Top donors: "
                + "; ".join(items) + ".")
    if "category" in ql or "spent" in ql or "spend" in ql or "where" in ql:
        items = [f"{c}: {rs(v)}" for c, v in res["by_category"].items()]
        return f"Total spending was {rs(s['total_outgoing'])}. By category: " + "; ".join(items) + "."
    if "balance" in ql or "closing" in ql or "reconcil" in ql:
        b = res["balance"]
        if b.get("expected_closing") is None:
            return "No opening balance was provided, so the balance could not be reconciled."
        return (f"Opening {rs(b['opening'])} + donations {rs(b['total_in'])} - expenses {rs(b['total_out'])} "
                f"= {rs(b['expected_closing'])}. Reported closing: {rs(b['reported_closing'] or 0)}. "
                f"Difference: {rs(b['difference'] or 0)}.")
    if "benford" in ql:
        bf = res["benford"]
        return (f"Benford test on {bf['n']} payment amounts: {bf['conformity']} "
                f"(p-value {bf['p_value']:.4f}).") if bf["p_value"] is not None else "Not enough payments for a Benford test."
    if "high" in ql or "serious" in ql or "flag" in ql or "issue" in ql or "problem" in ql:
        if not res["flags"]:
            return "There are no flagged issues this month."
        return "Findings: " + " ".join(f"{f['id']} [{f['severity']}] {f['detail']}" for f in res["flags"][:5])
    return ("I can answer questions about the score, payees, donors, spending by category, the balance, "
            "Benford's test and the flagged issues. (Add an Anthropic API key for free-form answers.)")


def chat_answer(question: str, res: dict, history: list[dict] | None = None,
                api_key: str | None = None) -> tuple[str, bool]:
    """Answer a user question from computed results only. Returns (answer, used_llm)."""
    data = json.dumps(results_for_llm(res), default=str)
    convo = []
    for m in (history or [])[-8:]:
        convo.append({"role": m["role"], "content": m["content"]})
    prompt = f"Audit results JSON (the only source of truth):\n{data}\n\nQuestion: {question}"
    text = _call_claude(prompt, api_key, history=convo, max_tokens=1200)
    return (text, True) if text else (_template_answer(question, res), False)
