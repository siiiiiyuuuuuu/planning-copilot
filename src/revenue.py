"""Turn TSMC's historical monthly revenue Excel into a clean monthly table.

Input : data/raw/tsmc/tsmc_historical_monthly_revenue.xlsx  (sheet "Consolidated")
Output: data/processed/tsmc_monthly_revenue.csv  (date, revenue in NT$ millions)

Run:  python src/revenue.py
"""
import os

import pandas as pd

RAW_PATH = "data/raw/tsmc/tsmc_historical_monthly_revenue.xlsx"
OUT_PATH = "data/processed/tsmc_monthly_revenue.csv"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Quarterly net revenue in NT$ billions, copied by hand from the
# "Net Revenue" line of TSMC's quarterly management reports in data/raw/tsmc/.
PUBLISHED_QUARTERS = {
    "2025Q1": 839.25,
    "2025Q2": 933.79,
    "2025Q3": 989.92,
    "2025Q4": 1046.09,
    "2026Q1": 1134.10,
    "2026Q2": 1270.38,
    "2026Q3": 1494.24,
}


def load_wide(path):
    """Read the Excel sheet and keep only the rows that are years."""
    raw = pd.read_excel(path, sheet_name="Consolidated", header=6)
    raw = raw.rename(columns={"Net Revenue": "year"})
    years = pd.to_numeric(raw["year"], errors="coerce")
    wide = raw[years.notna()].copy()
    wide["year"] = wide["year"].astype(int)
    return wide


def to_long(wide):
    """One row per year -> one row per month, sorted by date."""
    long = wide.melt(id_vars="year", value_vars=MONTHS,
                     var_name="month", value_name="revenue")
    text = long["year"].astype(str) + "-" + long["month"]
    long["date"] = pd.to_datetime(text, format="%Y-%b")
    long = long.dropna(subset=["revenue"])
    long = long.sort_values("date")
    long = long[["date", "revenue"]].reset_index(drop=True)
    return long


def check_totals(wide, long):
    """Compare our yearly sums with the Total column in the Excel file."""
    sums = long.groupby(long["date"].dt.year)["revenue"].sum()
    totals = wide.set_index("year")["Total"]
    months = long.groupby(long["date"].dt.year)["revenue"].count()
    check = pd.DataFrame({"months": months, "sum": sums, "total": totals})
    check["diff"] = check["sum"] - check["total"]
    return check


def check_quarters(long):
    """Compare our quarterly sums with the published quarterly revenue."""
    quarter = long["date"].dt.to_period("Q").astype(str)
    sums = long.groupby(quarter)["revenue"].sum() / 1000  # millions -> billions
    rows = []
    for name, published in PUBLISHED_QUARTERS.items():
        ours = round(sums[name], 2)
        rows.append({"quarter": name, "ours": ours, "published": published,
                     "diff": round(ours - published, 2)})
    return pd.DataFrame(rows)


def main():
    wide = load_wide(RAW_PATH)
    long = to_long(wide)

    print("Rows:", len(long))
    print("From:", long["date"].min().date(), "to:", long["date"].max().date())

    print("\nYearly sum vs Total column (NT$ millions)")
    print(check_totals(wide, long).round(1).to_string())

    print("\nQuarterly sum vs management reports (NT$ billions)")
    print(check_quarters(long).to_string(index=False))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    long.to_csv(OUT_PATH, index=False)
    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()
