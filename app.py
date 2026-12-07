"""TrustLedger: AI Transparency Auditor for Charities (Streamlit app).

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from audit import rs  # noqa: E402
from audit.fraud_rules import DEFAULTS  # noqa: E402
from audit.scoring import run_audit  # noqa: E402
from llm.explain import chat_answer, executive_summary, llm_available, template_summary  # noqa: E402
from reports.pdf_report import build_pdf  # noqa: E402

DATA = ROOT / "data"
SEV_COLORS = {"High": "#d64545", "Medium": "#e8a33d", "Low": "#4a90c2"}
PALETTE = ["#2f6fb0", "#3fa37a", "#e8a33d", "#8e6bbf", "#d64545", "#4ab3c7", "#b5895a", "#7a8a99", "#c76fa0"]
RISK_HEX = {"green": "#2e9d5b", "orange": "#e8a33d", "red": "#d64545"}

st.set_page_config(page_title="TrustLedger", page_icon="📒", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem;}
  .tl-card {border:1px solid #e6e8eb; border-radius:12px; padding:14px 16px; background:#fff;}
  .tl-score {font-size:46px; font-weight:800; line-height:1;}
  .tl-muted {color:#6b7280; font-size:13px;}
  .tl-pill {display:inline-block; padding:2px 10px; border-radius:999px; color:#fff; font-size:12px; font-weight:600;}
  .tl-hero {background:linear-gradient(135deg,#0f3d5e,#2f6fb0); color:#fff; border-radius:16px; padding:28px;}
  .tl-hero h1 {color:#fff; margin:0 0 6px 0;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data loading

def ensure_sample_data():
    needed = ["month1_incoming.csv", "month1_outgoing.csv", "month2_incoming.csv", "month2_outgoing.csv",
              "balances.json"]
    if not all((DATA / f).exists() for f in needed):
        sys.path.insert(0, str(DATA))
        import generate_data
        generate_data.main()


@st.cache_data(show_spinner=False)
def cached_audit(inc_csv: str, out_csv: str, hist_csv: str | None, opening, closing, prev_closing,
                 cfg_json: str, label: str):
    inc = pd.read_csv(io.StringIO(inc_csv), dtype=str, keep_default_na=False)
    out = pd.read_csv(io.StringIO(out_csv), dtype=str, keep_default_na=False)
    hist = pd.read_csv(io.StringIO(hist_csv), dtype=str, keep_default_na=False) if hist_csv else None
    return run_audit(inc, out, hist, opening, closing, prev_closing, json.loads(cfg_json), label)


def read_upload(f) -> str:
    return f.getvalue().decode("utf-8-sig", errors="replace")


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.markdown("## 📒 TrustLedger")
    st.caption("AI transparency auditor for charities")
    org = st.text_input("Organisation name", "Roshni Welfare Trust")
    source = st.radio("Data", ["Sample: Month 1 (clean)", "Sample: Month 2 (planted problems)", "Upload my CSVs"])

    inc_csv = out_csv = hist_csv = None
    opening = closing = prev_closing = None
    label = ""
    if source.startswith("Sample"):
        ensure_sample_data()
        bal = json.loads((DATA / "balances.json").read_text())
        key = "month1" if "Month 1" in source else "month2"
        inc_csv = (DATA / f"{key}_incoming.csv").read_text()
        out_csv = (DATA / f"{key}_outgoing.csv").read_text()
        if key == "month2":
            hist_csv = (DATA / "month1_outgoing.csv").read_text()  # Month 1 is the history baseline
        b = bal[key]
        label = b["label"]
        opening = st.number_input("Opening balance (Rs.)", value=float(b["opening_balance"]), step=1000.0)
        closing = st.number_input("Reported closing balance (Rs.)", value=float(b["reported_closing_balance"]),
                                  step=1000.0)
        prev_closing = st.number_input("Last month's closing balance (Rs.)",
                                       value=float(b["previous_month_closing"]), step=1000.0)
    else:
        fi = st.file_uploader("incoming.csv (donations)", type="csv")
        fo = st.file_uploader("outgoing.csv (expenses)", type="csv")
        fh = st.file_uploader("Previous months' outgoing CSVs (optional, for trends)", type="csv",
                              accept_multiple_files=True)
        if fi and fo:
            inc_csv, out_csv = read_upload(fi), read_upload(fo)
        if fh:
            hist_csv = pd.concat([pd.read_csv(io.StringIO(read_upload(h)), dtype=str, keep_default_na=False)
                                  for h in fh]).to_csv(index=False)
        use_bal = st.checkbox("I have balances to reconcile", value=False)
        if use_bal:
            opening = st.number_input("Opening balance (Rs.)", value=0.0, step=1000.0)
            closing = st.number_input("Reported closing balance (Rs.)", value=0.0, step=1000.0)
            pc = st.number_input("Last month's closing balance (Rs.) (0 = skip)", value=0.0, step=1000.0)
            prev_closing = pc or None

    with st.expander("Audit settings"):
        limit = st.number_input("Approval limit (Rs.)", value=float(DEFAULTS["approval_limit"]), step=5000.0)
        admin_pct = st.slider("Max admin / overhead share", 5, 40, int(DEFAULTS["admin_ratio_limit"] * 100), format="%d%%")
        approver_pct = st.slider("Max share approved by one person", 30, 100,
                                 int(DEFAULTS["approver_share_limit"] * 100), format="%d%%")
        holidays = st.multiselect("Office closed on", ["Saturday", "Sunday"], default=["Sunday"])
    cfg = {"approval_limit": limit, "admin_ratio_limit": admin_pct / 100,
           "approver_share_limit": approver_pct / 100,
           "weekend_days": [{"Saturday": 5, "Sunday": 6}[d] for d in holidays]}

    with st.expander("AI explanations (optional)"):
        key_in = st.text_input("Anthropic API key", type="password",
                               help="Or set the ANTHROPIC_API_KEY environment variable. Without a key, "
                                    "TrustLedger uses template explanations built from the same numbers.")
        api_key = key_in or os.environ.get("ANTHROPIC_API_KEY")
        st.caption("✅ Claude connected" if llm_available(api_key) else "Template mode (no API key)")

if not (inc_csv and out_csv):
    st.title("TrustLedger")
    st.info("Upload both incoming.csv and outgoing.csv in the sidebar, or pick a sample month.")
    st.markdown("**incoming.csv**: `date, donor_id, donor_name, amount, payment_method, campaign, reference_no`  \n"
                "**outgoing.csv**: `date, payee_id, payee_name, amount, category, purpose, receipt_no, approved_by`")
    st.stop()

with st.spinner("Auditing records..."):
    res = cached_audit(inc_csv, out_csv, hist_csv, opening, closing, prev_closing, json.dumps(cfg), label)
S = res["summary"]
dataset_key = f"{hash((inc_csv, out_csv, json.dumps(cfg)))}"

# ------------------------------------------------------------------ header

risk_hex = RISK_HEX[S["risk_color"]]
h1, h2 = st.columns([3, 1])
with h1:
    st.title(f"{org}: {S['period']}")
    st.caption(f"{S['n_incoming']} donations and {S['n_outgoing']} payments audited. "
               "Every number on this page is computed in Python; AI is only used to explain the results.")
with h2:
    st.markdown(f"<div class='tl-card' style='text-align:center;border-color:{risk_hex}'>"
                f"<div class='tl-muted'>Trust Score</div>"
                f"<div class='tl-score' style='color:{risk_hex}'>{S['score']}</div>"
                f"<span class='tl-pill' style='background:{risk_hex}'>{S['risk_label']}</span></div>",
                unsafe_allow_html=True)

tabs = st.tabs(["📊 Dashboard", "🚩 Flagged issues", "💬 Ask TrustLedger", "📄 Audit report",
                "🌍 Donor transparency page", "⬇️ Export"])


def base_layout(fig, h=330):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      font=dict(size=12), legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eef0f2")
    return fig


# ------------------------------------------------------------------ dashboard
with tabs[0]:
    b = res["balance"]
    c = st.columns(5)
    c[0].metric("Total incoming", rs(S["total_incoming"]))
    c[1].metric("Total outgoing", rs(S["total_outgoing"]))
    c[2].metric("Net for month", rs(S["net"]))
    if b.get("expected_closing") is not None:
        diff = b.get("difference")
        c[3].metric("Closing balance (computed)", rs(b["expected_closing"]),
                    delta=None if diff is None or abs(diff) <= 1 else f"{rs(diff)} vs reported",
                    delta_color="inverse")
    else:
        c[3].metric("Closing balance", "not provided")
    c[4].metric("Findings", S["n_flags"], delta=f"{S['n_high']} high" if S["n_high"] else "none high",
                delta_color="inverse" if S["n_high"] else "off")

    r1 = st.columns(2)
    cat = res["by_category"].reset_index()
    cat.columns = ["Category", "Amount"]
    fig = px.bar(cat.sort_values("Amount"), x="Amount", y="Category", orientation="h", title="Spending by category",
                 color_discrete_sequence=[PALETTE[0]], text=cat.sort_values("Amount")["Amount"].map(rs))
    fig.update_traces(textposition="outside", cliponaxis=False)
    r1[0].plotly_chart(base_layout(fig), width="stretch")

    mom = res["mom_table"]
    if mom["history_avg"].notna().any():
        m = mom.melt(id_vars="category", value_vars=["history_avg", "this_month"], var_name="Period", value_name="Amount")
        m["Period"] = m["Period"].map({"history_avg": "Previous months (avg)", "this_month": "This month"})
        fig = px.bar(m, x="category", y="Amount", color="Period", barmode="group", title="Month-over-month by category",
                     color_discrete_sequence=["#b8c4d0", PALETTE[0]])
        r1[1].plotly_chart(base_layout(fig), width="stretch")
    else:
        daily = res["outgoing"].dropna(subset=["date_parsed"]).groupby(res["outgoing"]["date_parsed"].dt.date)["amount_num"].sum()
        dinc = res["incoming"].dropna(subset=["date_parsed"]).groupby(res["incoming"]["date_parsed"].dt.date)["amount_num"].sum()
        fig = go.Figure()
        fig.add_scatter(x=list(dinc.index), y=dinc.cumsum(), name="Donations (cumulative)", line=dict(color=PALETTE[1]))
        fig.add_scatter(x=list(daily.index), y=daily.cumsum(), name="Spending (cumulative)", line=dict(color=PALETTE[0]))
        fig.update_layout(title="Cash flow through the month (upload previous months for a trend)")
        r1[1].plotly_chart(base_layout(fig), width="stretch")

    r2 = st.columns(2)
    tp = res["top_payees"].head(8).reset_index()
    tp.columns = ["Payee", "Amount", "Payments"]
    fig = px.bar(tp.sort_values("Amount"), x="Amount", y="Payee", orientation="h", title="Top payees",
                 hover_data=["Payments"], color_discrete_sequence=[PALETTE[3]])
    r2[0].plotly_chart(base_layout(fig), width="stretch")
    td = res["top_donors"].head(8).reset_index()
    td.columns = ["Donor", "Amount", "Donations"]
    fig = px.bar(td.sort_values("Amount"), x="Amount", y="Donor", orientation="h", title="Top donors",
                 hover_data=["Donations"], color_discrete_sequence=[PALETTE[1]])
    r2[1].plotly_chart(base_layout(fig), width="stretch")

    r3 = st.columns(2)
    bf = res["benford"]
    t = bf["table"]
    fig = go.Figure()
    fig.add_bar(x=t["digit"], y=t["observed_pct"], name="Observed", marker_color=PALETTE[0])
    fig.add_scatter(x=t["digit"], y=t["expected_pct"], name="Benford expected", mode="lines+markers",
                    line=dict(color=PALETTE[4]))
    sub = (f"{bf['conformity']} (p = {bf['p_value']:.4f}, n = {bf['n']})" if bf["p_value"] is not None
           else "Not enough payments for the test")
    fig.update_layout(title=f"Benford's Law: first digit of payments<br><sup>{sub}</sup>",
                      yaxis_tickformat=".0%", xaxis=dict(dtick=1))
    r3[0].plotly_chart(base_layout(fig), width="stretch")

    an = res["anomaly_table"].copy()
    an["flagged"] = an["row_id"].isin({r for f in res["flags"] if f["rule"] == "amount_anomaly" for r in f["row_ids"]})
    an["Status"] = an["flagged"].map({True: "Anomalous", False: "Normal"})
    fig = px.strip(an, x="category", y="amount_num", color="Status", hover_data=["row_id", "payee_name", "robust_z"],
                   title="Payment amounts per category (anomalies highlighted)", log_y=True,
                   color_discrete_map={"Normal": "#9fb3c8", "Anomalous": SEV_COLORS["High"]})
    fig.update_yaxes(title="Amount (Rs., log scale)")
    r3[1].plotly_chart(base_layout(fig), width="stretch")

    with st.expander("Payee behaviour clusters (KMeans)"):
        st.caption("Payees grouped by number of payments, average size and share of round amounts. "
                   "A payee alone in its cluster behaves unlike the others and is worth a look.")
        st.dataframe(res["clusters"], width="stretch", hide_index=True)

# ------------------------------------------------------------------ flags
with tabs[1]:
    flags = res["flags"]
    if not flags:
        st.success("No issues found. Every check passed for this month. ✅")
    else:
        f1, f2 = st.columns(2)
        sev = f1.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
        sections = sorted({f["section"] for f in flags})
        sec = f2.multiselect("Check type", sections, default=sections)
        shown = [f for f in flags if f["severity"] in sev and f["section"] in sec]
        table = pd.DataFrame([{"ID": f["id"], "Severity": f["severity"], "Type": f["section"], "Finding": f["title"],
                               "Amount involved": rs(f["amount"]), "Rows": len(f["row_ids"])} for f in shown])
        if not table.empty:
            st.dataframe(table.style.map(lambda v: f"color:{SEV_COLORS.get(v, '')};font-weight:600"
                                         if v in SEV_COLORS else "", subset=["Severity"]),
                         width="stretch", hide_index=True)
        st.markdown("#### Details and exact rows")
        for f in shown:
            with st.expander(f"{f['id']} · {f['severity']} · {f['title']}"):
                st.markdown(f"<span class='tl-pill' style='background:{SEV_COLORS[f['severity']]}'>{f['severity']}</span>"
                            f" <span class='tl-muted'>{f['section']}</span>", unsafe_allow_html=True)
                st.write(f["detail"])
                st.markdown(f"**Recommended action:** {f['recommendation']}")
                if f["row_ids"]:
                    src = res["outgoing"] if f["source"] == "outgoing" else res["incoming"]
                    rows = src[src["row_id"].isin(f["row_ids"])].drop(columns=["date_parsed", "amount_num"])
                    st.dataframe(rows, width="stretch", hide_index=True)

# ------------------------------------------------------------------ chat
with tabs[2]:
    st.caption("Ask about this month's audit. Answers use only the numbers computed by the audit engine."
               + ("" if llm_available(api_key) else " Template mode: add an API key in the sidebar for free-form answers."))
    hist_key = f"chat_{dataset_key}"
    st.session_state.setdefault(hist_key, [])
    examples = ["Which payee got the most money?", f"Why is my score {S['score']}?", "Does the balance reconcile?",
                "What are the most serious issues?"]
    ex_cols = st.columns(len(examples))
    clicked = None
    for col, q in zip(ex_cols, examples):
        if col.button(q, width="stretch"):
            clicked = q
    for m in st.session_state[hist_key]:
        with st.chat_message(m["role"]):
            st.write(m["content"])
    q = st.chat_input("e.g. How much went to food distribution?") or clicked
    if q:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ans, used = chat_answer(q, res, st.session_state[hist_key], api_key)
            st.write(ans)
        st.session_state[hist_key] += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]

# ------------------------------------------------------------------ report
with tabs[3]:
    sum_key = f"summary_{dataset_key}"
    if sum_key not in st.session_state:
        st.session_state[sum_key] = (template_summary(res), False)
    if llm_available(api_key):
        if st.button("✨ Write executive summary with Claude"):
            with st.spinner("Drafting..."):
                st.session_state[sum_key] = executive_summary(res, api_key)
    text, used = st.session_state[sum_key]
    st.markdown("#### Executive summary")
    st.write(text)
    st.caption("Written by Claude from computed results." if used else "Template summary built from computed results.")
    st.download_button("📄 Download PDF audit report", data=build_pdf(res, text, org),
                       file_name=f"TrustLedger_{S['period'].replace(' ', '_')}.pdf", mime="application/pdf",
                       type="primary")
    st.markdown("#### Recommendations")
    recs = list(dict.fromkeys(f["recommendation"] for f in res["flags"]))
    for r in recs or ["Keep current controls in place and publish the donor transparency page."]:
        st.markdown(f"- {r}")

# ------------------------------------------------------------------ donor page
with tabs[4]:
    st.markdown(f"<div class='tl-hero'><h1>Where your money went</h1>"
                f"<div>{org} · {S['period']} · independently checked by TrustLedger</div></div>",
                unsafe_allow_html=True)
    st.write("")
    admin_cats = {"admin", "administration", "overhead", "office", "rent"}
    byc = res["by_category"]
    admin_amt = float(byc[[c for c in byc.index if c.lower() in admin_cats]].sum())
    prog_amt = float(byc.sum()) - admin_amt
    d = st.columns(4)
    d[0].metric("Donations received", rs(S["total_incoming"]))
    d[1].metric("Spent on programmes", rs(prog_amt))
    d[2].metric("Of every Rs. 100 spent", f"Rs. {100 * prog_amt / max(byc.sum(), 1):.0f} reached programmes")
    d[3].metric("Trust Score", f"{S['score']} / 100")
    g = st.columns([3, 2])
    fig = px.pie(byc.reset_index(), names="category", values="amount_num", hole=0.55,
                 title="Spending by category", color_discrete_sequence=PALETTE)
    fig.update_traces(textinfo="percent+label")
    g[0].plotly_chart(base_layout(fig, 420), width="stretch")
    camp = res["by_campaign"].reset_index()
    camp.columns = ["Campaign", "Amount"]
    fig = px.bar(camp.sort_values("Amount"), x="Amount", y="Campaign", orientation="h", title="Donations by campaign",
                 color_discrete_sequence=[PALETTE[1]])
    g[1].plotly_chart(base_layout(fig, 420), width="stretch")
    st.markdown("##### How this was checked")
    st.write(f"All {S['n_outgoing']} payments and {S['n_incoming']} donations were checked for missing receipts, "
             f"duplicates, unusual amounts, split payments and balance errors. "
             + ("No issues were found." if not res["flags"] else
                f"{S['n_flags']} item(s) were referred to the trustees for review."))
    st.caption("This page shows totals only. No donor or payee names are published.")

# ------------------------------------------------------------------ export
with tabs[5]:
    st.markdown("**Cleaned data**: exact duplicates removed, invalid dates and zero/negative amounts dropped, "
                "dates and amounts standardised.  \n**Flagged data**: every original row with `flag_count`, "
                "`max_severity` and the findings it belongs to.")
    e = st.columns(2)
    drop = ["date_parsed", "amount_num"]
    e[0].download_button("Cleaned outgoing.csv", res["clean_outgoing"].to_csv(index=False), "cleaned_outgoing.csv")
    e[0].download_button("Cleaned incoming.csv", res["clean_incoming"].to_csv(index=False), "cleaned_incoming.csv")
    e[1].download_button("Flagged outgoing.csv", res["flagged_outgoing"].drop(columns=drop).to_csv(index=False),
                         "flagged_outgoing.csv")
    e[1].download_button("Flagged incoming.csv", res["flagged_incoming"].drop(columns=drop).to_csv(index=False),
                         "flagged_incoming.csv")
    findings = pd.DataFrame([{k: (", ".join(v) if k == "row_ids" else v) for k, v in f.items() if k != "metrics"}
                             for f in res["flags"]])
    st.download_button("All findings (findings.csv)", findings.to_csv(index=False), "findings.csv")
    st.markdown("Preview of flagged payments")
    fo = res["flagged_outgoing"]
    st.dataframe(fo[fo["flag_count"] > 0].drop(columns=drop), width="stretch", hide_index=True)
