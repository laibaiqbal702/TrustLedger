"""Benford's Law first-digit test, a classic forensic accounting technique."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from audit import make_flag

BENFORD = np.log10(1 + 1 / np.arange(1, 10))


def first_digits(amounts: pd.Series) -> pd.Series:
    a = pd.to_numeric(amounts, errors="coerce")
    a = a[(a > 0) & a.notna()]
    s = a.abs().astype(float).map(lambda x: f"{x:.6e}"[0])
    return s.astype(int)


def benford_test(df: pd.DataFrame, label: str = "outgoing", min_n: int = 30) -> tuple[dict, list[dict]]:
    """Returns (result table, flags). Uses chi-square goodness of fit and Mean Absolute Deviation (Nigrini)."""
    d = first_digits(df["amount_num"])
    n = int(len(d))
    observed = np.array([(d == k).sum() for k in range(1, 10)], dtype=float)
    expected = BENFORD * n
    table = pd.DataFrame({"digit": range(1, 10), "observed_pct": observed / max(n, 1),
                          "expected_pct": BENFORD, "observed_count": observed.astype(int)})
    result = {"n": n, "table": table, "chi2": None, "p_value": None, "mad": None, "conformity": "Not enough data"}
    flags: list[dict] = []
    if n < min_n:
        return result, flags
    chi2, p = stats.chisquare(observed, expected)
    mad = float(np.mean(np.abs(observed / n - BENFORD)))
    # Nigrini's MAD thresholds assume large samples (n >= ~300). Monthly charity ledgers are small,
    # so the verdict is driven by the chi-square p-value and MAD is reported as supporting evidence.
    conformity = ("Consistent with Benford's Law" if p >= 0.05 else
                  "Borderline" if p >= 0.01 else "Does not conform")
    result.update(chi2=float(chi2), p_value=float(p), mad=mad, conformity=conformity)
    if p < 0.01:
        excess = table.assign(gap=table.observed_pct - table.expected_pct).sort_values("gap", ascending=False)
        top = excess.head(3)
        digits = ", ".join(str(x) for x in top["digit"])
        suspicious = df[first_digits(df["amount_num"]).reindex(df.index).isin(top["digit"].tolist())]
        # narrow down to the payee contributing most to the excess digits
        by_payee = suspicious.groupby("payee_name").size().sort_values(ascending=False) if "payee_name" in df else None
        hint = ""
        rows = suspicious["row_id"].tolist()
        if by_payee is not None and len(by_payee):
            p0 = by_payee.index[0]
            hint = f" The biggest contributor is {p0} with {by_payee.iloc[0]} such payments."
            rows = suspicious[suspicious["payee_name"] == p0]["row_id"].tolist()
        flags.append(make_flag(
            "benford", "Statistical anomaly", "High" if mad >= 0.022 else "Medium",
            "Amounts do not follow Benford's Law",
            f"In natural financial data about 30% of amounts start with 1 and under 5% start with 9. "
            f"Here, leading digits {digits} appear far more often than expected "
            f"(chi-square p = {p:.4f}, MAD = {mad:.3f}, {conformity.lower()}). "
            f"This can indicate invented or manipulated amounts.{hint}",
            label, rows, float(df.loc[df["row_id"].isin(rows), "amount_num"].sum()),
            {"p_value": float(p), "mad": mad}))
    return result, flags
