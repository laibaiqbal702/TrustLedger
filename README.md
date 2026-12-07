# TrustLedger: AI Transparency Auditor for Charities

TrustLedger audits a charity's monthly books in seconds. You upload two CSV files, the donations that came in
and the payments that went out, and it checks every row for missing receipts, duplicates, balance errors, split
payments, unusual amounts and other warning signs. It grades each finding, gives the month a Trust Score from 0
to 100, writes a plain-English audit report as a PDF, and builds a public "where your money went" page for
donors. It was built for small charities and welfare trusts in Pakistan that keep their books in spreadsheets
and cannot afford a full audit every month.

> **Design principle:** every number comes from Python code. The AI (Claude) only *explains* the computed
> results and answers questions about them. It never calculates, so it cannot invent figures. Without an API
> key the app still works fully, using template explanations built from the same numbers.

![TrustLedger dashboard showing November 2026 with a Trust Score of 25](docs/screenshot.png)

<!-- Optional: record a short GIF of the demo, save it as docs/demo.gif and uncomment the line below. -->
<!-- ![TrustLedger demo](docs/demo.gif) -->

## Features

- **Trust Score (0 to 100)** with a risk label and a breakdown of every deduction.
- **Data quality checks:** missing purpose, receipt or approver, invalid dates, zero or negative amounts,
  duplicate rows, reused receipt and reference numbers.
- **Balance reconciliation:** opening + incoming - outgoing must equal the reported closing balance, and the
  opening balance must match last month's closing.
- **Fraud pattern rules:** split payments just under the approval limit, frequent payees, round-number bias,
  payments on the weekly holiday, one approver signing off most spending, high admin ratio, spending booked
  under the wrong category.
- **Statistics and machine learning:** per-category robust z-scores, Isolation Forest outliers, month-over-month
  category jumps, Benford's Law first-digit test, KMeans payee clustering.
- **Flagged issues** filterable by severity and check type, each finding showing the exact rows involved and a
  recommended action.
- **Ask TrustLedger chat** that answers questions from the computed results.
- **PDF audit report** with an executive summary, all findings and recommendations.
- **Donor transparency page** with totals and charts only, no donor or payee names.
- **Exports:** cleaned CSVs, flagged CSVs (every row with its findings) and a findings CSV.
- **Optional AI explanations** with Claude, with an automatic template fallback when there is no key.

## Tech stack

| Part | Tool |
|---|---|
| Language | Python 3.10+ (tested on 3.13) |
| UI | Streamlit |
| Data | pandas, NumPy |
| Machine learning and statistics | scikit-learn (Isolation Forest, KMeans), SciPy (chi-square) |
| Charts | Plotly |
| PDF | fpdf2 |
| AI explanations (optional) | Anthropic Python SDK, model `claude-opus-5-5` |
| Demo data | Faker (`en_PK` locale) |

## Folder structure

```
trustledger/
├── app.py                  # Streamlit UI: sidebar, dashboard, flags, chat, report, donor page, export
├── audit/
│   ├── __init__.py         # shared helpers (Rs. formatting)
│   ├── quality_checks.py   # A. data quality + balance reconciliation
│   ├── fraud_rules.py      # B. rule-based fraud patterns + DEFAULTS (thresholds)
│   ├── anomaly.py          # C. robust z-score, Isolation Forest, month-over-month, KMeans clustering
│   ├── benford.py          # C. Benford's Law test
│   └── scoring.py          # D. Trust Score + full audit pipeline (run_audit)
├── llm/
│   └── explain.py          # Claude explanations + chat, with template fallback
├── reports/
│   └── pdf_report.py       # PDF audit report (fpdf2)
├── data/
│   ├── generate_data.py    # creates the fake sample data below
│   ├── month1_incoming.csv # October 2026, clean
│   ├── month1_outgoing.csv
│   ├── month2_incoming.csv # November 2026, planted problems
│   ├── month2_outgoing.csv
│   └── balances.json       # opening / closing balances for both sample months
├── docs/
│   └── screenshot.png
├── .env.example            # documents the optional ANTHROPIC_API_KEY
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup and run

You need **Python 3.10 or newer** (3.11+ recommended) and Git. Check with `python --version`.

**Windows (PowerShell)**
```powershell
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
once and try the activate line again. In CMD the commands are the same.

**macOS / Linux**
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at **http://localhost:8501**. Stop it with `Ctrl+C` in the terminal. The first start can take
a few seconds while Streamlit loads.

The sample CSVs are already in `data/`. If they are missing, the app regenerates them on start, or you can run
`python data/generate_data.py` yourself. The generator uses a fixed seed, so it always produces the same files.

### Optional: AI explanations with Claude

The only setting is `ANTHROPIC_API_KEY` (see `.env.example`). The app does **not** read a `.env` file, so use
one of these:

1. Paste the key into the sidebar under **AI explanations (optional)**. It is only kept for that browser session.
2. Or set it in the terminal before starting the app:

```bash
# Windows PowerShell
$env:ANTHROPIC_API_KEY="sk-ant-..."
# macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-..."

streamlit run app.py
```

To use a different model, change `MODEL` in `llm/explain.py`. If the key is missing or a call fails,
TrustLedger falls back to template text automatically.

## How to use

1. In the sidebar, type the **Organisation name** (shown on the report and the donor page).
2. Under **Data**, pick **Sample: Month 1 (clean)** or **Sample: Month 2 (planted problems)**, or choose
   **Upload my CSVs** and upload `incoming.csv` and `outgoing.csv`.
3. When uploading, enter the opening balance, the reported closing balance and (optionally) last month's
   closing balance. You can also upload previous months' outgoing CSVs to turn on month-over-month checks.
4. Optional: open **Audit settings** to change thresholds such as the approval limit (default Rs. 50,000)
   and the weekly holiday (Sunday).
5. Read the results in the six tabs:
   - **Dashboard:** totals, balance, spending by category, top donors and payees, trends, Benford chart, anomaly plot.
   - **Flagged issues:** filter by severity and check type, then expand a finding to see the exact rows.
   - **Ask TrustLedger:** click an example question or type your own, such as "Which payee got the most money?".
   - **Audit report:** executive summary, recommendations and **Download PDF audit report**.
   - **Donor transparency page:** what you could share with donors. Totals only, no names.
   - **Export:** cleaned CSVs, flagged CSVs and all findings.

### CSV format

`incoming.csv`
```
date, donor_id, donor_name, amount, payment_method, campaign, reference_no
```
(a column named `campaign/purpose` is accepted too)

`outgoing.csv`
```
date, payee_id, payee_name, amount, category, purpose, receipt_no, approved_by
```

Optional `proof` column in `outgoing.csv`: if a payment has proof on file (for example `screenshot`), a missing
approver or receipt is graded Low instead of High. Use `YYYY-MM-DD` dates. Extra columns are ignored.

## How the score works

| Layer | File | What it checks |
|---|---|---|
| A. Data quality | `audit/quality_checks.py` | Missing fields, invalid dates, bad amounts, duplicates, reused numbers, balance reconciliation |
| B. Fraud patterns | `audit/fraud_rules.py` | Structuring, frequent payee, round numbers, holiday payments, approver concentration, admin ratio, category misuse |
| C. ML / statistics | `audit/anomaly.py`, `audit/benford.py` | Robust z-score + Isolation Forest, month-over-month jumps, Benford's Law (chi-square + MAD), KMeans |
| D. Scoring | `audit/scoring.py` | High / Medium / Low findings deduct 10 / 5 / 2 points from 100, capped per section (Data quality 20, Fraud 25, Statistical 20, Balance 15) |

## Sample data

`data/` holds two months of **completely fake** records for an invented charity, "Roshni Welfare Trust". Names
come from Faker's `en_PK` locale and the businesses are made up. No real donor data is included.

- **Month 1, October 2026:** 70 donations, 47 payments, clean books. Trust Score **100**.
- **Month 2, November 2026:** 65 donations, 78 payments, Trust Score **25** with **22 findings**, including:
  - Rs. 245,000 to Al-Noor Traders in 5 payments over 3 days, each just under the Rs. 50,000 limit
  - a closing balance Rs. 85,000 higher than the records support
  - a Rs. 385,000 electricity bill when a typical utilities payment is about Rs. 11,000
  - a duplicated expense row, a reused receipt number and a reused donation reference
  - a missing receipt, a missing approver and a missing purpose
  - transport payments whose first digits break Benford's Law
  - Sunday payments, an impossible date (31 November), a zero amount, a food supplier booked under
    Education, and admin spending above 15%

## Limitations

- Input is CSV only, with fixed column names. Excel files and bank statements must be converted first.
- The checks find **risks that need review, not proof of fraud**. A flagged payment can have an honest reason.
- Results are only as good as the records. Payments that were never written down cannot be detected.
- Default thresholds (Rs. 50,000 limit, Sunday holiday, 15% admin) suit a small Pakistani charity and may need
  changing for other organisations.
- Month-over-month checks need previous months' data. With a single month they are skipped.
- Without an API key, the chat answers a fixed set of question types (score, payees, donors, categories,
  balance, Benford, serious issues).
- Nothing is saved between sessions, and there are no user accounts.
- With an API key, the computed results (including names from the uploaded files) are sent to the Anthropic API
  to write explanations. Use template mode for data you cannot share.

## Future work

- Read Excel files and bank statements directly, and match each payment to a bank transaction.
- Attach receipts and transfer screenshots to payments.
- Reports and the donor page in Urdu.
- Multi-month dashboards and saved history per charity, with trustee logins.
- A shareable public link for the donor transparency page.
- Thresholds tuned to each organisation's size and more rules learned from real audit cases.

## License

Add a license before publishing (MIT is a common choice): on GitHub, Add file, Create new file, name it
`LICENSE`, then pick a template.
