"""Downloadable PDF audit report (fpdf2): summary, findings, recommendations."""
from __future__ import annotations

from datetime import date

from fpdf import FPDF

from audit import rs

COLORS = {"High": (200, 40, 40), "Medium": (225, 140, 20), "Low": (70, 130, 180),
          "green": (30, 140, 70), "orange": (225, 140, 20), "red": (200, 40, 40)}


def _t(text) -> str:
    """Core PDF fonts are Latin-1 only: replace characters they can't draw."""
    s = str(text)
    for a, b in {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                 "…": "...", "•": "-", " ": " ", "−": "-", "≥": ">=", "≤": "<="}.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


class Report(FPDF):
    org = "Charity"

    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(120)
        self.cell(0, 6, _t(f"TrustLedger audit report - {self.org}"), align="L")
        self.ln(8)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(140)
        self.cell(0, 6, _t(f"Page {self.page_no()}  |  All figures computed by the TrustLedger audit engine. "
                           f"Findings are risk indicators for review, not proof of wrongdoing."), align="C")


def build_pdf(res: dict, summary_text: str, org_name: str = "Charity") -> bytes:
    s, b = res["summary"], res["balance"]
    pdf = Report(format="A4")
    pdf.org = org_name
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()
    W = pdf.w - pdf.l_margin - pdf.r_margin

    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(20)
    pdf.cell(0, 10, _t(f"Monthly Audit Report: {s['period']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(90)
    pdf.cell(0, 6, _t(f"{org_name}  |  Generated {date.today():%d %B %Y}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # score box
    col = COLORS[s["risk_color"]]
    y = pdf.get_y()
    pdf.set_fill_color(*col)
    pdf.rect(pdf.l_margin, y, 48, 28, style="F")
    pdf.set_xy(pdf.l_margin, y + 3)
    pdf.set_text_color(255)
    pdf.set_font("Helvetica", "B", 24)
    pdf.cell(48, 12, str(s["score"]), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(48, 8, _t(f"Trust Score / 100 - {s['risk_label']}"), align="C")

    # key figures to the right
    pdf.set_text_color(30)
    figures = [("Donations received", rs(s["total_incoming"])), ("Money spent", rs(s["total_outgoing"])),
               ("Net for the month", rs(s["net"])),
               ("Findings (High / Med / Low)", f"{s['n_high']} / {s['n_medium']} / {s['n_low']}")]
    for i, (k, v) in enumerate(figures):
        pdf.set_xy(pdf.l_margin + 54, y + i * 7)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(60, 7, _t(k))
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, _t(v))
    pdf.set_y(y + 34)

    def heading(t):
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(20)
        pdf.cell(0, 8, _t(t), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(200)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + W, pdf.get_y())
        pdf.ln(2)

    heading("1. Executive summary")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40)
    pdf.multi_cell(W, 5.2, _t(summary_text), new_x="LMARGIN", new_y="NEXT")

    heading("2. Balance reconciliation")
    pdf.set_font("Helvetica", "", 10)
    if b.get("expected_closing") is None:
        pdf.multi_cell(W, 5.2, "No opening balance was provided, so the balance was not reconciled.",
                       new_x="LMARGIN", new_y="NEXT")
    else:
        rows = [("Opening balance", rs(b["opening"])), ("+ Donations", rs(b["total_in"])),
                ("- Expenses", rs(b["total_out"])), ("= Expected closing", rs(b["expected_closing"]))]
        if b.get("reported_closing") is not None:
            rows += [("Reported closing", rs(b["reported_closing"])), ("Difference", rs(b["difference"]))]
        for k, v in rows:
            pdf.cell(60, 6, _t(k))
            pdf.cell(0, 6, _t(v), new_x="LMARGIN", new_y="NEXT")

    heading("3. Where the money went")
    total = max(float(res["by_category"].sum()), 1.0)
    maxv = max(float(res["by_category"].max()), 1.0) if len(res["by_category"]) else 1.0
    pdf.set_font("Helvetica", "", 9)
    for cat, v in res["by_category"].items():
        pdf.cell(42, 6, _t(cat))
        bw = (W - 42 - 52) * float(v) / maxv
        yy = pdf.get_y()
        pdf.set_fill_color(60, 110, 170)
        pdf.rect(pdf.get_x(), yy + 1.2, max(bw, 0.5), 3.6, style="F")
        pdf.set_x(pdf.l_margin + W - 52)
        pdf.cell(52, 6, _t(f"{rs(v)} ({float(v) / total:.0%})"), align="R", new_x="LMARGIN", new_y="NEXT")

    heading("4. Findings")
    if not res["flags"]:
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(W, 5.2, "No issues were found. All checks passed.", new_x="LMARGIN", new_y="NEXT")
    for f in res["flags"]:
        if pdf.get_y() > pdf.h - 45:
            pdf.add_page()
        c = COLORS[f["severity"]]
        pdf.set_fill_color(*c)
        pdf.set_text_color(255)
        pdf.set_font("Helvetica", "B", 8)
        pdf.cell(16, 5.5, f["severity"].upper(), align="C", fill=True)
        pdf.set_text_color(20)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 5.5, _t(f"  {f['id']}  {f['title']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(50)
        pdf.multi_cell(W, 4.8, _t(f["detail"]), new_x="LMARGIN", new_y="NEXT")
        if f["row_ids"]:
            ids = ", ".join(f["row_ids"][:12]) + (f" (+{len(f['row_ids']) - 12} more)" if len(f["row_ids"]) > 12 else "")
            pdf.set_text_color(110)
            pdf.multi_cell(W, 4.5, _t(f"Records: {ids}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    heading("5. Recommendations")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40)
    seen = []
    for f in res["flags"]:
        if f["recommendation"] not in seen:
            seen.append(f["recommendation"])
    if not seen:
        seen = ["Keep the current controls: receipts for every payment, two-person approval, monthly bank "
                "reconciliation, and publish this transparency report to donors."]
    for i, r in enumerate(seen, 1):
        pdf.multi_cell(W, 5.2, _t(f"{i}. {r}"), new_x="LMARGIN", new_y="NEXT")

    heading("6. Method")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(80)
    pdf.multi_cell(W, 4.8, _t(
        "Rule-based data quality checks (missing fields, invalid dates and amounts, duplicates, balance "
        "reconciliation); rule-based fraud patterns (split payments under the approval limit, frequent payees, "
        "round amounts, holiday payments, approver concentration, admin ratio, off-category spending); "
        "statistics and machine learning (robust z-scores per category with an Isolation Forest, "
        "month-over-month category comparison, Benford's Law first-digit test). Each finding carries a severity; "
        "the Trust Score starts at 100 and deducts 10/5/2 points per High/Medium/Low finding, capped per section. "
        "All numbers come from Python code. Where an AI model is used, it only rewrites computed results in plain "
        "language."), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
