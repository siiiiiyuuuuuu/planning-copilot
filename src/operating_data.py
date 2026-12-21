"""Turn TSMC's historical operating data into clean tables (planning AI, step 5).

Input : data/raw/tsmc/tsmc_historical_operating_data.xlsx  (sheet "Quarterly", from TSMC investor relations)
Output: data/processed/tsmc_wafer_shipments_quarterly.csv  (wafers shipped per quarter, thousand 12-inch equivalent)
        data/processed/tsmc_capacity_annual.csv             (annual capacity, thousand 12-inch equivalent)
        data/processed/tsmc_node_share_quarterly.csv        (share of wafer revenue by technology node, %)

Capital expenditures are not in this file; src/capex.py reads them from the PDF reports.

Run:  python src/operating_data.py
"""
import os
import re

import pandas as pd

RAW_PATH = "data/raw/tsmc/tsmc_historical_operating_data.xlsx"
SHEET = "Quarterly"
SHIPMENTS_PATH = "data/processed/tsmc_wafer_shipments_quarterly.csv"
CAPACITY_PATH = "data/processed/tsmc_capacity_annual.csv"
NODE_SHARE_PATH = "data/processed/tsmc_node_share_quarterly.csv"

# Node rows used for the split, most advanced first. From 2Q26 TSMC merged four mature rows into
# two ("90nm-0.13um" and "0.15nm+") and filled the merged rows back to 1997, while the old rows
# stop at 1Q26. Using the merged rows gives every quarter the same nodes and counts nothing twice;
# MERGED is only used to check that the merged rows match the old ones.
NODES = ["2nm", "3nm", "5nm", "7nm", "10nm", "16nm", "20nm", "28nm",
         "40/45nm", "65nm", "90nm-0.13um", "0.15nm+"]
MERGED = {"90nm-0.13um": ["90nm", "0.11/0.13um"],
          "0.15nm+": ["0.15/0.18um", "0.25um+"]}
RENAME = {"0.15nm+": "0.15um+"}   # TSMC's label means 0.15 micron and larger


def read_grid(path):
    """Read the sheet as a plain grid: Excel rows as rows, column 0 holds the row labels."""
    return pd.read_excel(path, sheet_name=SHEET, header=None)


def to_period(label):
    """'3Q26' -> Period('2026Q3'). Two-digit years from 90 to 99 are the 1990s."""
    quarter, yy = int(label[0]), int(label[2:])
    year = 1900 + yy if yy >= 90 else 2000 + yy
    return pd.Period(year=year, quarter=quarter, freq="Q")


def quarter_columns(grid):
    """Find the header row (dozens of labels like '3Q26') and map each column to its quarter."""
    for _, row in grid.iterrows():
        is_label = row.astype(str).str.fullmatch(r"[1-4]Q\d{2}")
        if is_label.sum() > 8:
            return {col: to_period(row[col]) for col in row.index[is_label]}
    raise ValueError("No header row with quarter labels such as '3Q26'")


def find_row(grid, label, prefix=False):
    """Row index whose label (column 0) equals `label`, or starts with it when prefix=True."""
    names = grid[0].astype(str).str.strip()
    hits = names[names.str.startswith(label)] if prefix else names[names == label]
    if len(hits) != 1:
        raise ValueError(f"Expected one row labelled {label!r}, found {len(hits)}")
    return hits.index[0]


def to_number(cell):
    """Excel cell -> float. '-' and empty cells are missing; '0%' is a text zero."""
    if isinstance(cell, str):
        text = cell.strip().replace(",", "")
        if text in ("", "-"):
            return float("nan")
        if text.endswith("%"):
            return float(text[:-1]) / 100
        return float(text)
    return float(cell)   # a number; an empty cell is already NaN


def row_values(grid, row, quarters):
    """One row of the grid as a Series indexed by quarter."""
    return pd.Series({period: to_number(grid.at[row, col]) for col, period in quarters.items()})


def wafer_shipments(grid, quarters):
    """Wafers shipped each quarter, thousand 12-inch equivalent. TSMC starts the series in 1Q97."""
    row = find_row(grid, "Quarterly Wafer Shipments", prefix=True)
    shipments = row_values(grid, row, quarters).dropna().rename("wafers_k")
    shipments.index.name = "quarter"
    return shipments


def annual_capacity(grid, quarters):
    """Annual capacity, thousand 12-inch equivalent wafers, written in each year's 4Q column.

    Up to 2014 TSMC gives exact numbers; from 2015 only '> 9,000' (at least) or '~17,000' (about).
    """
    row = find_row(grid, "Annual Capacity", prefix=True)
    records = []
    for col, period in quarters.items():
        cell = grid.at[row, col]
        if pd.isna(cell) or str(cell).strip() in ("", "-"):
            continue
        if period.quarter != 4:
            raise ValueError(f"Capacity found outside a 4Q column: {period}")
        text = cell.strip() if isinstance(cell, str) else f"{cell:,.0f}"
        basis = "at least" if text.startswith(">") else "about" if text.startswith("~") else "exact"
        records.append({"year": period.year,
                        "capacity_k": float(re.sub(r"[^\d.]", "", text)),
                        "reported": text,
                        "basis": basis})
    return pd.DataFrame(records).set_index("year")


def node_shares(grid, quarters):
    """Share of wafer revenue by node (fractions), plus the old rows used only for the check.

    Quarters before TSMC split revenue by node are dropped.
    """
    start = find_row(grid, "Wafer Revenue by Technology", prefix=True)
    section = grid.loc[start + 1:]
    names = NODES + [old for olds in MERGED.values() for old in olds]
    table = pd.DataFrame({name: row_values(grid, find_row(section, name), quarters) for name in names})
    table = table[table[NODES].notna().any(axis=1)]
    table.index.name = "quarter"
    return table


def missing_quarters(index):
    """Quarters missing between the first and the last one (should be none)."""
    full = pd.period_range(index.min(), index.max(), freq="Q")
    return [str(q) for q in full.difference(index)]


def check_node_shares(table):
    """Each quarter should add up to about 100% (TSMC rounds every node to a whole percent),
    and each merged row should equal the old rows it replaced, in the quarters that have both."""
    total = table[NODES].fillna(0).sum(axis=1) * 100
    gaps = {}
    for merged, olds in MERGED.items():
        both = table[olds].notna().any(axis=1) & table[merged].notna()
        diff = (table.loc[both, merged] - table.loc[both, olds].fillna(0).sum(axis=1)) * 100
        gaps[merged] = diff.abs().max()
    return total, gaps


def main():
    grid = read_grid(RAW_PATH)
    quarters = quarter_columns(grid)
    shipments = wafer_shipments(grid, quarters)
    capacity = annual_capacity(grid, quarters)
    shares = node_shares(grid, quarters)
    total, gaps = check_node_shares(shares)

    print(f"每季出貨片數：{shipments.index[0]} 到 {shipments.index[-1]}，共 {len(shipments)} 季"
          "（千片，約當 12 吋晶圓）")
    print("  中間缺的季度：", missing_quarters(shipments.index) or "沒有")
    print("  最近 4 季：", "、".join(f"{q} {v:,.0f}" for q, v in shipments.tail(4).items()))

    print(f"\n每年產能：{capacity.index[0]} 到 {capacity.index[-1]}，共 {len(capacity)} 年（千片，約當 12 吋晶圓）")
    rough = capacity[capacity["basis"] != "exact"]
    print(f"  {rough.index[0]} 年起台積電只公布大概的數字（> 是至少，~ 是大約）：")
    print("  " + "、".join(f"{year} {text}" for year, text in rough["reported"].items()))

    print(f"\n各製程營收佔比：{shares.index[0]} 到 {shares.index[-1]}，共 {len(shares)} 季（佔晶圓營收的 %）")
    print("  中間缺的季度：", missing_quarters(shares.index) or "沒有")
    print(f"  每季加總介於 {total.min():.0f}% 到 {total.max():.0f}%（每個製程都四捨五入到整數 %）")
    off = total[(total < 98) | (total > 102)]
    if len(off):
        print("  注意，這幾季加總離 100% 太遠：", "、".join(f"{q} {v:.0f}%" for q, v in off.items()))
    for merged, gap in gaps.items():
        print(f"  合併的 {RENAME.get(merged, merged)} 和舊的細分列，最多差 {gap:.0f} 個百分點")
    latest = shares[NODES].iloc[-1] * 100
    print(f"  {shares.index[-1]}：" + "、".join(f"{RENAME.get(n, n)} {v:.0f}%" for n, v in latest.items() if v > 0))

    os.makedirs(os.path.dirname(SHIPMENTS_PATH), exist_ok=True)
    shipments.to_csv(SHIPMENTS_PATH)
    capacity.to_csv(CAPACITY_PATH)
    (shares[NODES].fillna(0) * 100).round(1).rename(columns=RENAME).to_csv(NODE_SHARE_PATH)
    print(f"\nSaved: {SHIPMENTS_PATH}")
    print(f"Saved: {CAPACITY_PATH}")
    print(f"Saved: {NODE_SHARE_PATH}")


if __name__ == "__main__":
    main()
