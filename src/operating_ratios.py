"""Three rough ratios on TSMC's spending, pricing and capacity (planning AI, step 5).

- Capex ÷ revenue, per year: the share of revenue TSMC put into new fabs and equipment.
- Revenue per wafer, per quarter: revenue ÷ wafers shipped, in NT$ thousand per 12-inch equivalent wafer.
- Rough utilization, per quarter: wafers shipped × 4 ÷ that year's capacity.

Why they are rough:
- Revenue is TSMC's total revenue in NT$. It includes revenue that is not from wafers (for example
  advanced packaging), so revenue per wafer moves with product mix and the exchange rate, not only
  with wafer prices.
- Capacity is one number per year, and "× 4" assumes it is spread evenly over the four quarters.
- Wafers shipped are not wafers made: a quarter that ships out of inventory, or fabs running above
  their rated capacity, can push utilization above 100% even when capacity is exact.
- From 2015 TSMC gives capacity only as "more than X" (2024: "about X"). Dividing by X then gives an
  upper bound of utilization.
- 2004–2007 capex has no "Others" row, so those years are slightly low.

Input : data/processed/tsmc_monthly_revenue.csv           (src/revenue.py)
        data/processed/tsmc_wafer_shipments_quarterly.csv  (src/operating_data.py)
        data/processed/tsmc_capacity_annual.csv            (src/operating_data.py)
        data/processed/tsmc_capex_annual.csv               (src/capex.py)
        data/processed/tsmc_capex_quarterly.csv            (src/capex.py)
Output: data/processed/tsmc_ratios_quarterly.csv  (one row per quarter)
        data/processed/tsmc_ratios_annual.csv     (one row per year)
        figures/tsmc_operating_ratios.png

Run:  python src/operating_ratios.py
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw to a file, do not open a window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from baseline import load
from operating_data import CAPACITY_PATH, SHIPMENTS_PATH, missing_quarters
from plot_revenue import BLUE, GREY, TEXT, style

CAPEX_ANNUAL_PATH = "data/processed/tsmc_capex_annual.csv"
CAPEX_QUARTERLY_PATH = "data/processed/tsmc_capex_quarterly.csv"
QUARTERLY_PATH = "data/processed/tsmc_ratios_quarterly.csv"
ANNUAL_PATH = "data/processed/tsmc_ratios_annual.csv"
FIG_PATH = "figures/tsmc_operating_ratios.png"
BAND = "#f2f2f2"  # light grey behind the years whose capacity is only "more than X"

# A number TSMC said itself, to see whether the rough utilization lands in the right range:
# on the 1Q09 earnings call, TSMC's CFO said first-quarter utilization was below 40%.
REPORTED_QUARTER = pd.Period("2009Q1", freq="Q")
REPORTED_BELOW = 40


def quarterly_revenue():
    """Monthly revenue added up to quarters, NT$ billion. A quarter counts only if all 3 months are in."""
    monthly = load()                                        # NT$ million, one row per month
    by_quarter = monthly.groupby(monthly.index.to_period("Q"))
    total = by_quarter.sum(min_count=3) / 1000              # fewer than 3 months -> empty
    return total.dropna().rename("revenue_ntd_bn")


def read_quarterly(path, column):
    """One column of a quarterly CSV, indexed by quarter ('2025Q3' -> Period)."""
    table = pd.read_csv(path, index_col="quarter")
    table.index = pd.PeriodIndex(table.index, freq="Q")
    return table[column]


def quarterly_table(revenue, wafers, capacity, capex):
    """One row per quarter: revenue, wafers shipped, capex, that year's capacity, and the ratios.

    A ratio is left empty when one of its inputs is missing (for example 2026 capacity).
    """
    table = pd.concat([revenue, wafers, capex], axis=1).sort_index()
    year = table.index.year
    table["capacity_k"] = capacity["capacity_k"].reindex(year).to_numpy()
    table["capacity_basis"] = capacity["basis"].reindex(year).to_numpy()
    table["revenue_per_wafer_ntd_k"] = table["revenue_ntd_bn"] / table["wafers_k"] * 1000
    table["utilization_pct"] = table["wafers_k"] * 4 / table["capacity_k"] * 100
    table["capex_to_revenue_pct"] = table["capex_ntd_bn"] / table["revenue_ntd_bn"] * 100
    table.index.name = "quarter"
    return table


def annual_table(quarterly, capacity, capex):
    """One row per year: the four quarters added up, plus capacity, capex and the yearly ratios.

    A year gets a revenue or wafer total only when all four of its quarters are in.
    """
    by_year = quarterly.groupby(quarterly.index.year)
    table = pd.DataFrame({"revenue_ntd_bn": by_year["revenue_ntd_bn"].sum(min_count=4),
                          "wafers_k": by_year["wafers_k"].sum(min_count=4)})
    table = table.join(capacity[["capacity_k", "basis"]].rename(columns={"basis": "capacity_basis"}),
                       how="outer")
    table = table.join(capex[["capex_ntd_bn", "note"]].rename(columns={"note": "capex_note"}),
                       how="outer")
    table["capex_to_revenue_pct"] = table["capex_ntd_bn"] / table["revenue_ntd_bn"] * 100
    table["revenue_per_wafer_ntd_k"] = table["revenue_ntd_bn"] / table["wafers_k"] * 1000
    table["utilization_pct"] = table["wafers_k"] / table["capacity_k"] * 100   # = average of the 4 quarters
    table.index.name = "year"
    return table.dropna(how="all")                          # drop a year with nothing complete yet (2026)


def year_to_date(quarterly, annual):
    """Capex ÷ revenue for the quarters reported so far in a year that has no full-year capex yet.

    Returns a dict like {"label": "2026 Q1–Q3", "capex": ..., "revenue": ..., "pct": ...}, or None.
    """
    both = quarterly.dropna(subset=["capex_ntd_bn", "revenue_ntd_bn"])
    if both.empty:
        return None
    year = both.index.year.max()
    if year in annual.index and pd.notna(annual.at[year, "capex_to_revenue_pct"]):
        return None                                         # the full year is already in the yearly series
    quarters = both[both.index.year == year]
    if list(quarters.index.quarter) != list(range(1, len(quarters) + 1)):
        return None                                         # needs Q1, Q2, ... with no gap
    capex, revenue = quarters["capex_ntd_bn"].sum(), quarters["revenue_ntd_bn"].sum()
    return {"year": year, "label": f"{year} Q1–Q{len(quarters)}",
            "capex": capex, "revenue": revenue, "pct": capex / revenue * 100}


def label_point(ax, x, y, text, dx=8, dy=0, ha="left"):
    """Write a value next to a point, in text colour."""
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                fontsize=9, color=TEXT, annotation_clip=False)


def quarter_name(period):
    """Period('2009Q1') -> '1Q09', the way TSMC writes quarters."""
    return f"{period.quarter}Q{period.year % 100:02d}"


def plot_capex(ax, annual, ytd):
    """Yearly capex ÷ revenue. Hollow markers: a year with incomplete capex, and the year so far."""
    years = annual.dropna(subset=["capex_to_revenue_pct"])
    x = pd.to_datetime(years.index.astype(str) + "-07-01")   # a yearly value sits in the middle of its year
    y = years["capex_to_revenue_pct"]
    partial = years["capex_note"].notna().to_numpy()
    ax.plot(x, y, color=BLUE, linewidth=1.8)
    ax.plot(x[~partial], y[~partial], "o", color=BLUE, markersize=4.5)
    ax.plot(x[partial], y[partial], "o", markerfacecolor="white", markeredgecolor=BLUE, markersize=4.5)
    peak = int(y.to_numpy().argmax())
    for i in sorted({peak, len(y) - 1}):                   # the highest year and the latest full year
        label_point(ax, x[i], y.iloc[i], f"{years.index[i]}: {y.iloc[i]:.0f}%", dx=0, dy=12, ha="center")
    if ytd:
        x_ytd = pd.Timestamp(f"{ytd['year']}-07-01")
        ax.plot([x[-1], x_ytd], [y.iloc[-1], ytd["pct"]], color=BLUE, linewidth=1.2, linestyle=(0, (2, 2)))
        ax.plot(x_ytd, ytd["pct"], "o", markerfacecolor="white", markeredgecolor=BLUE, markersize=4.5)
        label_point(ax, x_ytd, ytd["pct"], f"{ytd['label']}: {ytd['pct']:.0f}%")
    ax.set_title("Capital expenditure ÷ revenue, per year (%)", loc="left", fontsize=11, color=TEXT)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))


def plot_price(ax, shown):
    """Quarterly revenue per wafer, with the first and the latest value written on the chart."""
    per_wafer = shown["revenue_per_wafer_ntd_k"].dropna()
    x = per_wafer.index.to_timestamp()
    ax.plot(x, per_wafer, color=BLUE, linewidth=1.8)
    first, last = per_wafer.index[0], per_wafer.index[-1]
    label_point(ax, x[0], per_wafer[first], f"{quarter_name(first)}: {per_wafer[first]:,.0f}", dx=0, dy=12)
    label_point(ax, x[-1], per_wafer[last], f"{quarter_name(last)}: {per_wafer[last]:,.0f}")
    ax.set_title("Revenue per wafer shipped, per quarter (NT$ thousands per 12-inch equivalent wafer)",
                 loc="left", fontsize=11, color=TEXT)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def plot_utilization(ax, shown):
    """Quarterly rough utilization. Dashed on a grey band where capacity is only 'more than X'."""
    util = shown.dropna(subset=["utilization_pct"])
    x = util.index.to_timestamp()
    y = util["utilization_pct"]
    rough = (util["capacity_basis"] != "exact").to_numpy()
    first_rough = int(rough.argmax()) if rough.any() else len(util)   # first quarter with "more than X"
    ax.plot(x[:first_rough], y.iloc[:first_rough], color=BLUE, linewidth=1.8)
    if first_rough < len(util):
        start = max(first_rough - 1, 0)                    # start one quarter early so the line connects
        ax.plot(x[start:], y.iloc[start:], color=BLUE, linewidth=1.8, linestyle=(0, (3, 2)))
        ax.axvspan(x[first_rough], util.index[-1].end_time, color=BAND, zorder=0, linewidth=0)
        ax.text(x[first_rough], 0.03, "  Capacity reported only as \"more than X\": upper bound",
                transform=ax.get_xaxis_transform(), va="bottom", fontsize=8.5, color=GREY)
    ax.axhline(100, color=GREY, linewidth=0.8, linestyle=(0, (2, 2)))
    low = y.idxmin()
    text = f"{quarter_name(low)}: {y[low]:.0f}%"
    if low == REPORTED_QUARTER:
        text += f"  (TSMC said below {REPORTED_BELOW}%)"
    label_point(ax, low.to_timestamp(), y[low], text)
    label_point(ax, x[-1], y.iloc[-1], f"{quarter_name(util.index[-1])}: {y.iloc[-1]:.0f}%")
    ax.set_title("Rough utilization: wafers shipped in the quarter × 4 ÷ that year's capacity (%)",
                 loc="left", fontsize=11, color=TEXT)
    ax.set_ylim(0, max(120, y.max() + 5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))


def plot(quarterly, annual, ytd, path=FIG_PATH):
    """Three charts on one page with the same time axis, starting where quarterly revenue starts."""
    start = quarterly["revenue_ntd_bn"].first_valid_index()
    shown = quarterly.loc[start:]
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    plot_capex(top, annual, ytd)
    plot_price(middle, shown)
    plot_utilization(bottom, shown)
    for ax in (top, middle, bottom):
        style(ax)
    bottom.set_xlim(pd.Timestamp(f"{start.year}-01-01"), pd.Timestamp(f"{shown.index[-1].year + 1}-01-01"))

    fig.suptitle(f"TSMC capital spending, revenue per wafer and utilization, {start.year}–{shown.index[-1].year}",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.01,
             "Revenue is total NT$ revenue, including non-wafer revenue such as advanced packaging; "
             "revenue per wafer also moves with mix and FX.\n"
             "Hollow markers: capex without the \"Others\" line (2007) and the latest year so far.\n"
             "Utilization can pass 100% when TSMC ships from inventory or runs fabs above rated capacity.",
             fontsize=8, color=GREY, va="bottom")
    fig.tight_layout(rect=(0, 0.055, 0.9, 0.97))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def join_values(series, fmt):
    """'2021 40.2%、2022 44.1%' for printing."""
    return "、".join(f"{key} {fmt(value)}" for key, value in series.items())


def main():
    revenue = quarterly_revenue()
    wafers = read_quarterly(SHIPMENTS_PATH, "wafers_k")
    capex_q = read_quarterly(CAPEX_QUARTERLY_PATH, "capex_ntd_bn")
    capacity = pd.read_csv(CAPACITY_PATH, index_col="year")
    capex = pd.read_csv(CAPEX_ANNUAL_PATH, index_col="year")

    quarterly = quarterly_table(revenue, wafers, capacity, capex_q)
    annual = annual_table(quarterly, capacity, capex)
    ytd = year_to_date(quarterly, annual)

    print(f"季營收：{revenue.index[0]} 到 {revenue.index[-1]}，共 {len(revenue)} 季"
          f"（只算三個月都有的季度；中間缺的：{'、'.join(missing_quarters(revenue.index)) or '沒有'}）")
    print(f"出貨片數：{wafers.index[0]} 到 {wafers.index[-1]}；年產能：{capacity.index[0]} 到 {capacity.index[-1]} 年")

    pct = "{:.1f}%".format
    ratio = annual["capex_to_revenue_pct"].dropna()
    print(f"\n1. 資本支出佔營收（每年）：{ratio.index[0]} 到 {ratio.index[-1]} 年，共 {len(ratio)} 年")
    no_revenue = annual.index[annual["capex_ntd_bn"].notna() & annual["revenue_ntd_bn"].isna()]
    if len(no_revenue):
        print(f"  {'、'.join(map(str, no_revenue))} 年有資本支出，但沒有整年營收（季營收從 {revenue.index[0]} 開始），沒算")
    partial = annual.index[annual["capex_note"].notna() & annual["capex_to_revenue_pct"].notna()]
    if len(partial):
        print(f"  {'、'.join(map(str, partial))} 年的資本支出少了「其他」那一列，比例略低")
    print("  最近 5 年：" + join_values(ratio.tail(5), pct))
    print(f"  最高：{ratio.idxmax()} 年 {ratio.max():.1f}%；最低：{ratio.idxmin()} 年 {ratio.min():.1f}%")
    if ytd:
        print(f"  {ytd['label']}：{ytd['pct']:.1f}%（資本支出 {ytd['capex']:,.0f} ÷ 營收 {ytd['revenue']:,.0f}，十億台幣）")
    by_quarter = quarterly["capex_to_revenue_pct"].dropna()
    print("  有每季資本支出的季度：" + join_values(by_quarter, pct))

    per_wafer = quarterly["revenue_per_wafer_ntd_k"].dropna()
    first, last = per_wafer.index[0], per_wafer.index[-1]
    print(f"\n2. 每片平均營收（千元台幣，約當 12 吋晶圓）：{first} 到 {last}")
    print(f"  {first} {per_wafer[first]:,.0f} → {last} {per_wafer[last]:,.0f}，是 {per_wafer[last] / per_wafer[first]:.1f} 倍")
    print("  最近 4 季：" + join_values(per_wafer.tail(4), "{:,.0f}".format))

    util = quarterly["utilization_pct"].dropna()
    print(f"\n3. 產能利用率（粗估）：{util.index[0]} 到 {util.index[-1]}")
    no_capacity = quarterly.index[quarterly["wafers_k"].notna() & quarterly["capacity_k"].isna()]
    if len(no_capacity):
        years = sorted(set(no_capacity.year))
        print(f"  {'、'.join(map(str, years))} 年的產能還沒公布，這幾季先空著")
    low = util.idxmin()
    print(f"  最低的一季：{low} {util[low]:.1f}%")
    if REPORTED_QUARTER in util.index:
        print(f"  對照：粗估 {REPORTED_QUARTER} 是 {util[REPORTED_QUARTER]:.1f}%；"
              f"台積電財務長在那一季的法說會說不到 {REPORTED_BELOW}%")
    rough = (quarterly["capacity_basis"] != "exact") & quarterly["utilization_pct"].notna()
    over = quarterly["utilization_pct"] > 100
    if rough.any():
        since = quarterly.index[rough][0].year
        print(f"  {since} 年起產能只公布「超過 X」（或「大約 X」），算出來是上限")
        print(f"  超過 100% 的季度：{since} 年以前 {(over & ~rough).sum()} 季、之後 {(over & rough).sum()} 季")
    yearly = annual["utilization_pct"].dropna()
    print("  每年（全年出貨 ÷ 全年產能）最近 5 年：" + join_values(yearly.tail(5), "{:.0f}%".format))

    os.makedirs(os.path.dirname(QUARTERLY_PATH), exist_ok=True)
    quarterly.round(3).to_csv(QUARTERLY_PATH)
    annual.round(3).to_csv(ANNUAL_PATH)
    plot(quarterly, annual, ytd)
    print(f"\nSaved: {QUARTERLY_PATH}")
    print(f"Saved: {ANNUAL_PATH}")
    print(f"Saved: {FIG_PATH}")


if __name__ == "__main__":
    main()
