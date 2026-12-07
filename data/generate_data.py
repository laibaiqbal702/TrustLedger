"""
Generate synthetic demo data for TrustLedger.

Month 1 (October 2026)  -> clean books, Trust Score should be ~90+
Month 2 (November 2026) -> planted problems:
    * exact duplicate expense row + duplicate receipt / donation reference numbers
    * split payments just under the Rs. 50,000 approval limit (Al-Noor Traders)
    * missing receipt number and missing approver
    * closing balance that does not reconcile
    * an overpaid vendor (one bill ~20x the normal size)
    * a batch of payments that violates Benford's Law
    * weekend payments, an invalid date, a zero amount, category misuse, high admin spend

All names are fake (Faker en_PK locale + invented business names).

Run from the project root:
    python data/generate_data.py
"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

OUT_DIR = Path(__file__).resolve().parent
SEED = 42

# Fake payees, each with a "home" category and a typical payment size (median, spread)
PAYEES = [
    ("P001", "Al-Noor Traders", "Food Distribution", 32000, 0.35),
    ("P002", "Madina Grain Suppliers", "Food Distribution", 28000, 0.35),
    ("P003", "Shifa Medical Store", "Medical Aid", 14000, 0.55),
    ("P004", "Rahmat Clinic & Lab", "Medical Aid", 22000, 0.45),
    ("P005", "Iqra Books & Stationers", "Education", 9000, 0.5),
    ("P006", "Al-Huda School Fees Account", "Education", 65000, 0.3),
    ("P007", "Bright Power Services", "Utilities", 18000, 0.25),
    ("P008", "City Water & Gas Billing", "Utilities", 7500, 0.3),
    ("P009", "Rasheed Goods Transport", "Transport", 4500, 0.45),
    ("P010", "Safar Rent-a-Car", "Transport", 3200, 0.4),
    ("P011", "Field Staff Payroll", "Salaries", 26000, 0.25),
    ("P012", "Office Admin Petty Cash", "Admin", 3500, 0.6),
    ("P013", "Pak Office Supplies", "Admin", 6000, 0.5),
    ("P014", "Gulberg Properties (Office Rent)", "Rent", 95000, 0.0),
]
# Approximate payments per month per payee in a clean month
FREQ = {"P001": 3, "P002": 3, "P003": 5, "P004": 4, "P005": 3, "P006": 2, "P007": 1,
        "P008": 2, "P009": 5, "P010": 4, "P011": 8, "P012": 4, "P013": 2, "P014": 1}

PURPOSES = {
    "Food Distribution": ["Ration bags for 40 families", "Flour and rice for monthly ration drive",
                          "Iftar packs", "Cooking oil and pulses"],
    "Medical Aid": ["Medicines for free clinic", "Lab tests for patients", "Dialysis support",
                    "Insulin for diabetic patients"],
    "Education": ["School fees for sponsored students", "Books and uniforms", "Stationery kits"],
    "Utilities": ["Electricity bill - community centre", "Water and gas bill"],
    "Transport": ["Ration delivery transport", "Patient pick and drop", "Vehicle hire for field visit"],
    "Salaries": ["Monthly salary - field worker", "Monthly salary - clinic assistant"],
    "Admin": ["Office tea and refreshments", "Printer toner and paper", "Mobile top-up for staff"],
    "Rent": ["Office rent"],
}
APPROVERS = ["Sana Malik", "Usman Qureshi", "Farah Javed"]
CAMPAIGNS = ["Zakat Fund", "Ramadan Ration Drive", "Education Sponsorship", "Medical Relief",
             "General Donation"]
METHODS = ["Bank Transfer", "JazzCash", "Easypaisa", "Cash", "Cheque", "Card"]


def working_days(year: int, month: int) -> list[date]:
    """Mon-Sat days in a month (Sunday is the weekly holiday)."""
    d = date(year, month, 1)
    days = []
    while d.month == month:
        if d.weekday() != 6:
            days.append(d)
        d += timedelta(days=1)
    return days


def money(x: float) -> int:
    return int(max(100, round(x)))


def make_incoming(fake: Faker, rng: random.Random, year: int, month: int, n: int, start_ref: int):
    days = working_days(year, month)
    donors = [(f"D{100 + i}", fake.name()) for i in range(35)]
    rows = []
    for i in range(n):
        did, dname = rng.choice(donors)
        # log-uniform amounts from Rs. 1,000 to Rs. 125,000 (naturally Benford-like)
        amt = money(10 ** rng.uniform(3, 5.1))
        rows.append({
            "date": rng.choice(days).isoformat(),
            "donor_id": did,
            "donor_name": dname,
            "amount": amt,
            "payment_method": rng.choice(METHODS),
            "campaign": rng.choice(CAMPAIGNS),
            "reference_no": f"DN-{year}{month:02d}-{start_ref + i:04d}",
        })
    return rows


def make_outgoing(rng: random.Random, nprng: np.random.Generator, year: int, month: int, start_rcpt: int):
    days = working_days(year, month)
    rows = []
    rc = start_rcpt
    for pid, pname, cat, median, spread in PAYEES:
        k = FREQ[pid]
        # spread payments for the same payee across the month
        chosen = sorted(rng.sample(days, k))
        for d in chosen:
            amt = median if spread == 0 else nprng.lognormal(np.log(median), spread)
            amt = money(amt)
            if cat != "Rent" and amt % 1000 == 0:
                amt += rng.randint(11, 389)
            # keep clean months well clear of the approval limit band
            if 44000 <= amt < 50000:
                amt = rng.randint(36000, 43000)
            rows.append({
                "date": d.isoformat(),
                "payee_id": pid,
                "payee_name": pname,
                "amount": amt,
                "category": cat,
                "purpose": rng.choice(PURPOSES[cat]),
                "receipt_no": f"RC-{year}{month:02d}-{rc:04d}",
                "approved_by": rng.choice(APPROVERS),
            })
            rc += 1
    return rows, rc


def sort_df(rows):
    df = pd.DataFrame(rows)
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def main():
    rng = random.Random(SEED)
    nprng = np.random.default_rng(SEED)
    fake = Faker("en_PK")
    Faker.seed(SEED)

    # ---------------- Month 1: October 2026 (clean) ----------------
    inc1 = make_incoming(fake, rng, 2026, 10, 70, 1)
    out1, _ = make_outgoing(rng, nprng, 2026, 10, 1)
    inc1_df, out1_df = sort_df(inc1), sort_df(out1)

    opening1 = 1_250_000
    closing1 = opening1 + int(inc1_df.amount.sum()) - int(out1_df.amount.sum())

    # ---------------- Month 2: November 2026 (planted problems) ----------------
    inc2 = make_incoming(fake, rng, 2026, 11, 65, 1)
    out2, rc = make_outgoing(rng, nprng, 2026, 11, 1)

    # 1) Split payments / structuring: Rs. 245,000 to Al-Noor Traders, 5 payments in 3 days
    for d, amt in [("2026-11-17", 49000), ("2026-11-17", 48500), ("2026-11-18", 49500),
                   ("2026-11-19", 49000), ("2026-11-19", 49000)]:
        out2.append({"date": d, "payee_id": "P001", "payee_name": "Al-Noor Traders", "amount": amt,
                     "category": "Food Distribution", "purpose": "Bulk ration purchase",
                     "receipt_no": f"RC-202611-{rc:04d}", "approved_by": "Usman Qureshi"})
        rc += 1

    # 2) Overpaid vendor: electricity bill ~20x normal
    out2.append({"date": "2026-11-12", "payee_id": "P007", "payee_name": "Bright Power Services",
                 "amount": 385000, "category": "Utilities",
                 "purpose": "Electricity bill - community centre",
                 "receipt_no": f"RC-202611-{rc:04d}", "approved_by": "Usman Qureshi"})
    rc += 1

    # 3) Benford-violating batch: 14 transport payments all starting with 7, 8 or 9
    batch_amounts = [9800, 9500, 8900, 9700, 8700, 7900, 9900, 8800, 9600, 7800, 9400, 8600, 9300, 7700]
    for i, amt in enumerate(batch_amounts):
        out2.append({"date": f"2026-11-{2 + i * 2 if 2 + i * 2 <= 28 else 28:02d}",
                     "payee_id": "P015", "payee_name": "Crescent Logistics", "amount": amt,
                     "category": "Transport", "purpose": "Ration delivery transport",
                     "receipt_no": f"RC-202611-{rc:04d}", "approved_by": "Usman Qureshi"})
        rc += 1

    # 4) Missing receipt and missing approver
    out2.append({"date": "2026-11-21", "payee_id": "P013", "payee_name": "Pak Office Supplies",
                 "amount": 27450, "category": "Admin", "purpose": "Office furniture",
                 "receipt_no": "", "approved_by": "Usman Qureshi"})
    out2.append({"date": "2026-11-24", "payee_id": "P012", "payee_name": "Office Admin Petty Cash",
                 "amount": 18200, "category": "Admin", "purpose": "",
                 "receipt_no": f"RC-202611-{rc:04d}", "approved_by": ""})
    rc += 1

    # 5) Extra admin spend so the admin ratio goes above the threshold
    for d, amt, p in [("2026-11-05", 64300, "Staff lunch and event"), ("2026-11-26", 58750, "Office renovation"),
                      ("2026-11-27", 41200, "Laptop for office")]:
        out2.append({"date": d, "payee_id": "P013", "payee_name": "Pak Office Supplies", "amount": amt,
                     "category": "Admin", "purpose": p, "receipt_no": f"RC-202611-{rc:04d}",
                     "approved_by": "Usman Qureshi"})
        rc += 1

    # 6) Spending outside declared category: food supplier booked under Education
    out2.append({"date": "2026-11-10", "payee_id": "P002", "payee_name": "Madina Grain Suppliers",
                 "amount": 36780, "category": "Education", "purpose": "Books and uniforms",
                 "receipt_no": f"RC-202611-{rc:04d}", "approved_by": "Usman Qureshi"})
    rc += 1

    # 7) Weekend (Sunday) payments
    for d, amt in [("2026-11-08", 23450), ("2026-11-22", 31870)]:
        out2.append({"date": d, "payee_id": "P004", "payee_name": "Rahmat Clinic & Lab", "amount": amt,
                     "category": "Medical Aid", "purpose": "Lab tests for patients",
                     "receipt_no": f"RC-202611-{rc:04d}", "approved_by": "Usman Qureshi"})
        rc += 1

    # 8) Invalid date and zero amount
    out2.append({"date": "2026-11-31", "payee_id": "P009", "payee_name": "Rasheed Goods Transport",
                 "amount": 5250, "category": "Transport", "purpose": "Ration delivery transport",
                 "receipt_no": f"RC-202611-{rc:04d}", "approved_by": "Farah Javed"})
    rc += 1
    out2.append({"date": "2026-11-14", "payee_id": "P005", "payee_name": "Iqra Books & Stationers",
                 "amount": 0, "category": "Education", "purpose": "Stationery kits",
                 "receipt_no": f"RC-202611-{rc:04d}", "approved_by": "Sana Malik"})
    rc += 1

    out2_df = sort_df(out2)
    # 9) Exact duplicate expense row (same payee, amount, date and receipt number)
    dup_src = out2_df[out2_df.payee_name == "Rahmat Clinic & Lab"].iloc[0]
    out2_df = pd.concat([out2_df, dup_src.to_frame().T], ignore_index=True)
    # 10) Reused receipt number on a different payment
    reused = out2_df[out2_df.payee_name == "Shifa Medical Store"].iloc[0]["receipt_no"]
    idx = out2_df[out2_df.payee_name == "Madina Grain Suppliers"].index[0]
    out2_df.loc[idx, "receipt_no"] = reused
    out2_df = out2_df.sort_values("date", kind="stable").reset_index(drop=True)

    inc2_df = sort_df(inc2)
    # 11) Duplicate donation reference number
    inc2_df.loc[10, "reference_no"] = inc2_df.loc[3, "reference_no"]

    opening2 = closing1
    true_closing2 = opening2 + int(inc2_df.amount.sum()) - int(pd.to_numeric(out2_df.amount).sum())
    reported_closing2 = true_closing2 + 85000  # books claim Rs. 85,000 more than the records support

    inc1_df.to_csv(OUT_DIR / "month1_incoming.csv", index=False)
    out1_df.to_csv(OUT_DIR / "month1_outgoing.csv", index=False)
    inc2_df.to_csv(OUT_DIR / "month2_incoming.csv", index=False)
    out2_df.to_csv(OUT_DIR / "month2_outgoing.csv", index=False)

    balances = {
        "month1": {"label": "October 2026", "opening_balance": opening1,
                   "reported_closing_balance": closing1, "previous_month_closing": opening1},
        "month2": {"label": "November 2026", "opening_balance": opening2,
                   "reported_closing_balance": reported_closing2, "previous_month_closing": closing1},
    }
    (OUT_DIR / "balances.json").write_text(json.dumps(balances, indent=2))

    print(f"Month 1: {len(inc1_df)} donations, {len(out1_df)} expenses, closing Rs. {closing1:,}")
    print(f"Month 2: {len(inc2_df)} donations, {len(out2_df)} expenses, "
          f"reported closing Rs. {reported_closing2:,} (true Rs. {true_closing2:,})")
    print(f"Files written to {OUT_DIR}")


if __name__ == "__main__":
    main()
