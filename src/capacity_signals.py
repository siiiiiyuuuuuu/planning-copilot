"""Where TSMC's revenue growth came from, and when its capacity was tight or loose (planning AI, step 5).

Revenue = wafers shipped × revenue per wafer, so a change in revenue has two parts:
- volume: the change in wafers shipped, valued at the earlier revenue per wafer
- price : the change in revenue per wafer, on the later number of wafers
The two parts add up exactly to the change in revenue. Revenue growth stands in for demand
growth, as in steps 3 and 4.

"Price" is revenue per wafer, not a price list. It also rises when TSMC sells more advanced
nodes, when non-wafer revenue such as advanced packaging grows, and when the NT$ weakens. The
share of wafer revenue from 7 nm and below (what TSMC calls advanced technologies) is added so
the mix part can be seen.

Capacity condition, per year, from rough utilization (wafers shipped ÷ capacity, made in
src/operating_ratios.py):
- tight : 100% or more, so TSMC shipped at least as many wafers as its reported capacity
- loose : below 85%, about 10 points under a typical year (the 1997–2025 median is about 95%)
- normal: in between
Per year, not per quarter: capacity is one number per year, and quarters also move with the
season. From 2015 capacity is only "more than X", so utilization is an upper bound: a loose
year is loose for sure, but a tight year from 2015 on needs other evidence as well.

Input : data/processed/tsmc_ratios_quarterly.csv      (src/operating_ratios.py)
        data/processed/tsmc_ratios_annual.csv         (src/operating_ratios.py)
        data/processed/tsmc_node_share_quarterly.csv  (src/operating_data.py)
Output: data/processed/tsmc_capacity_signals_annual.csv  (one row per year)
        data/processed/tsmc_volume_price_quarterly.csv   (one row per quarter)
        figures/tsmc_capacity_signals.png

Run:  python src/capacity_signals.py   (after python src/operating_ratios.py)
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw to a file, do not open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, StrMethodFormatter

from operating_data import NODE_SHARE_PATH
from operating_ratios import ANNUAL_PATH, QUARTERLY_PATH, label_point, plot_capex, quarter_name, year_to_date
from plot_revenue import BLUE, GREY, TEXT, style

ANNUAL_OUT = "data/processed/tsmc_capacity_signals_annual.csv"
QUARTERLY_OUT = "data/processed/tsmc_volume_price_quarterly.csv"
FIG_PATH = "figures/tsmc_capacity_signals.png"

ORANGE = "#f47230"                        # second series colour, after BLUE
TIGHT_BAND = "#ebebeb"                    # solid grey behind tight years
LOOSE_LINES = "#cccccc"                   # diagonal lines behind loose years
ADVANCED = ["2nm", "3nm", "5nm", "7nm"]   # TSMC's "advanced technologies": 7 nm and below
TIGHT_AT = 100                            # rough utilization (%) at or above this: tight
LOOSE_BELOW = 85                          # rough utilization (%) below this: loose
NAMES = {"tight": "吃緊", "loose": "寬鬆", "normal": "普通"}
COLUMNS = ["revenue_ntd_bn", "wafers_k", "revenue_per_wafer_ntd_k",
           "revenue_growth_pct", "wafer_growth_pct", "per_wafer_growth_pct",
           "revenue_change_ntd_bn", "volume_ntd_bn", "price_ntd_bn", "volume_pp", "price_pp",
           "advanced_share_pct", "utilization_pct"]


def read_tables():
    """The quarterly and yearly tables made by operating_ratios.py ('2025Q3' -> Period)."""
    quarterly = pd.read_csv(QUARTERLY_PATH, index_col="quarter")
    quarterly.index = pd.PeriodIndex(quarterly.index, freq="Q")
    annual = pd.read_csv(ANNUAL_PATH, index_col="year")
    return quarterly, annual


def split_growth(table, lag):
    """Split each row's change in revenue into volume and price, against the row `lag` steps earlier.

    lag=1 on the yearly table compares a year with the year before; lag=4 on the quarterly table
    compares a quarter with the same quarter a year earlier.
        volume = (wafers - earlier wafers) × earlier revenue per wafer
        price  = (revenue per wafer - earlier revenue per wafer) × wafers
    volume + price = revenue - earlier revenue, so volume_pp + price_pp = revenue growth (%).
    """
    before = table.reindex(table.index - lag)              # the earlier row, lined up with each row
    before.index = table.index
    revenue, wafers = table["revenue_ntd_bn"], table["wafers_k"]
    per_wafer = revenue / wafers * 1000                    # NT$ thousand per wafer
    per_wafer_before = before["revenue_ntd_bn"] / before["wafers_k"] * 1000
    volume = (wafers - before["wafers_k"]) * per_wafer_before / 1000   # NT$ billion
    price = (per_wafer - per_wafer_before) * wafers / 1000             # NT$ billion
    return pd.DataFrame({
        "revenue_growth_pct": (revenue / before["revenue_ntd_bn"] - 1) * 100,
        "wafer_growth_pct": (wafers / before["wafers_k"] - 1) * 100,
        "per_wafer_growth_pct": (per_wafer / per_wafer_before - 1) * 100,
        "revenue_change_ntd_bn": revenue - before["revenue_ntd_bn"],
        "volume_ntd_bn": volume,
        "price_ntd_bn": price,
        "volume_pp": volume / before["revenue_ntd_bn"] * 100,
        "price_pp": price / before["revenue_ntd_bn"] * 100,
    })


def year_to_date_split(quarterly):
    """The latest year so far (Q1 to the latest quarter) against the same quarters a year earlier.

    Returns {"year": 2026, "label": "2026 Q1–Q3", "split": one row of split_growth}, or None when
    the latest quarter is a Q4 (the full year is then in the yearly table already).
    """
    last = quarterly.dropna(subset=["revenue_ntd_bn", "wafers_k"]).index[-1]
    if last.quarter == 4:
        return None
    sums = {}
    for year in (last.year - 1, last.year):
        quarters = pd.period_range(f"{year}Q1", f"{year}Q{last.quarter}", freq="Q")
        sums[year] = quarterly.loc[quarters, ["revenue_ntd_bn", "wafers_k"]].sum(min_count=len(quarters))
    table = pd.DataFrame(sums).T                           # two rows: last year, this year
    return {"year": last.year, "label": f"{last.year} Q1–Q{last.quarter}",
            "split": split_growth(table, 1).loc[last.year]}


def advanced_share(quarterly):
    """Share of wafer revenue from 7 nm and below (%): per quarter, and per year.

    The yearly share adds up the four quarters: advanced revenue ÷ revenue. A year needs all
    four quarters.
    """
    nodes = pd.read_csv(NODE_SHARE_PATH, index_col="quarter")
    nodes.index = pd.PeriodIndex(nodes.index, freq="Q")
    by_quarter = nodes[ADVANCED].sum(axis=1).rename("advanced_share_pct")
    revenue = quarterly["revenue_ntd_bn"].reindex(by_quarter.index)
    year = by_quarter.index.year
    advanced_revenue = (by_quarter / 100 * revenue).groupby(year).sum(min_count=4)
    by_year = advanced_revenue / revenue.groupby(year).sum(min_count=4) * 100
    return by_quarter, by_year.rename("advanced_share_pct").rename_axis("year")


def condition(utilization):
    """'tight', 'normal' or 'loose' for each year; empty where utilization is missing.

    pd.cut puts each value into a range: [-inf, 85) loose, [85, 100) normal, [100, inf) tight.
    """
    bins = [-np.inf, LOOSE_BELOW, TIGHT_AT, np.inf]
    labels = pd.cut(utilization, bins=bins, labels=["loose", "normal", "tight"], right=False)
    return labels.astype(object)


def runs(labels, wanted):
    """Back-to-back years with the same label, as (first, last): [(2009, 2009), (2023, 2024)]."""
    spans = []
    for year in labels.index[labels == wanted]:
        if spans and spans[-1][1] == year - 1:
            spans[-1] = (spans[-1][0], year)               # one more year in the same run
        else:
            spans.append((year, year))                     # a new run starts
    return spans


def span_name(first, last):
    """(2020, 2022) -> '2020–2022', (2009, 2009) -> '2009'."""
    return str(first) if first == last else f"{first}–{last}"


def long_run(yearly, start, end):
    """Growth from `start` to `end` as multiples, and the shares that came from volume and from price.

    Revenue multiple = wafer multiple × per-wafer multiple, e.g. 11.8 = 4.2 × 2.8.
    Logs turn × into +, so the two shares add up to 100%: log 11.8 = log 4.2 + log 2.8.
    """
    revenue = yearly.at[end, "revenue_ntd_bn"] / yearly.at[start, "revenue_ntd_bn"]
    wafers = yearly.at[end, "wafers_k"] / yearly.at[start, "wafers_k"]
    volume_share = np.log(wafers) / np.log(revenue) * 100
    return {"revenue": revenue, "wafers": wafers, "per_wafer": revenue / wafers,
            "volume_share": volume_share, "price_share": 100 - volume_share}


def mid_year(years):
    """A yearly value sits in the middle of its year on the time axis, as in operating_ratios.py."""
    return pd.to_datetime([f"{year}-07-01" for year in years])


def mark_years(ax, labels):
    """Solid grey behind tight years, diagonal lines behind loose years."""
    for year, label in labels.items():
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        if label == "tight":
            ax.axvspan(start, end, color=TIGHT_BAND, linewidth=0, zorder=0)
        elif label == "loose":
            ax.axvspan(start, end, facecolor="none", edgecolor=LOOSE_LINES, hatch="///",
                       linewidth=0, zorder=0)


def name_runs(ax, labels):
    """Write 'Tight' or 'Loose' at the top of each run of years."""
    for wanted, text in (("tight", "Tight"), ("loose", "Loose")):
        for first, last in runs(labels, wanted):
            start, end = pd.Timestamp(f"{first}-01-01"), pd.Timestamp(f"{last + 1}-01-01")
            ax.text(start + (end - start) / 2, 0.97, text, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color=GREY)


def stack(ax, x, parts, filled=True):
    """Stacked bars that can go below zero: positive parts pile up from 0, negative parts pile down."""
    up, down = np.zeros(len(x)), np.zeros(len(x))
    for values, colour, name in parts:
        values = np.asarray(values, dtype=float)
        bottom = np.where(values >= 0, up, down)
        if filled:
            ax.bar(x, values, bottom=bottom, width=250, color=colour, edgecolor="white", linewidth=1,
                   label=name)
        else:                                              # the year so far: outline only
            ax.bar(x, values, bottom=bottom, width=250, facecolor="white", edgecolor=colour, linewidth=1.2)
        up += np.where(values >= 0, values, 0)
        down += np.where(values < 0, values, 0)


def plot_split(ax, yearly, ytd):
    """Each year's revenue growth as volume and price bars; the black tick is the total."""
    split = yearly.dropna(subset=["volume_pp", "price_pp"])
    x = mid_year(split.index)
    stack(ax, x, [(split["volume_pp"], BLUE, "Volume: wafers shipped"),
                  (split["price_pp"], ORANGE, "Price: revenue per wafer")])
    total = split["revenue_growth_pct"]
    ax.plot(x, total, linestyle="none", marker="_", markersize=12, markeredgewidth=2, color=TEXT,
            label="Revenue growth (total)")
    for year in sorted({total.idxmin(), total.idxmax()}):  # the worst and the best year
        dy = -10 if total[year] < 0 else 10                # below a fall, above a rise
        label_point(ax, mid_year([year])[0], total[year], f"{year}: {total[year]:+.0f}%", dx=0, dy=dy,
                    ha="center")
    if ytd:
        x_ytd = mid_year([ytd["year"]])
        row = ytd["split"]
        stack(ax, x_ytd, [([row["volume_pp"]], BLUE, None), ([row["price_pp"]], ORANGE, None)], filled=False)
        ax.plot(x_ytd, [row["revenue_growth_pct"]], linestyle="none", marker="_", markersize=12,
                markeredgewidth=2, color=TEXT)
        label_point(ax, x_ytd[0], row["revenue_growth_pct"], f"{ytd['label']}: {row['revenue_growth_pct']:+.0f}%",
                    dx=0, dy=10, ha="center")
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_title("Revenue growth split into volume and price (percentage points of the year before's revenue)",
                 loc="left", fontsize=11, color=TEXT, pad=24)
    handles, names = ax.get_legend_handles_labels()       # legend order: volume, price, total
    order = [names.index(name) for name in ("Volume: wafers shipped", "Price: revenue per wafer",
                                            "Revenue growth (total)")]
    ax.legend([handles[i] for i in order], [names[i] for i in order], loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=3, frameon=False, fontsize=9, handlelength=1.4, borderaxespad=0.2)
    parts = split[["volume_pp", "price_pp"]]
    if ytd:
        parts = pd.concat([parts, ytd["split"][["volume_pp", "price_pp"]].to_frame().T])
    tallest = parts.clip(lower=0).sum(axis=1).max()        # highest top of a bar pile
    deepest = parts.clip(upper=0).sum(axis=1).min()        # lowest bottom of a bar pile
    ax.set_ylim(min(-10, np.floor(deepest / 10) * 10 - 5), tallest * 1.25)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.0f}" if value else "0"))


def plot_yearly_utilization(ax, yearly, first_year):
    """Rough utilization per year, with the two lines that set tight and loose.

    Dashed with hollow markers from the first year whose capacity is only 'more than X'.
    """
    util = yearly.loc[first_year:, "utilization_pct"].dropna()
    x = mid_year(util.index)
    rough = (yearly.loc[util.index, "capacity_basis"] != "exact").to_numpy()
    first_rough = int(rough.argmax()) if rough.any() else len(util)
    ax.plot(x[:first_rough], util.iloc[:first_rough], color=BLUE, linewidth=1.8, marker="o", markersize=4.5)
    if first_rough < len(util):
        start = max(first_rough - 1, 0)                    # start one year early so the line connects
        ax.plot(x[start:], util.iloc[start:], color=BLUE, linewidth=1.8, linestyle=(0, (3, 2)))
        ax.plot(x[first_rough:], util.iloc[first_rough:], "o", markerfacecolor="white",
                markeredgecolor=BLUE, markersize=4.5)
    for level, text in ((TIGHT_AT, f"{TIGHT_AT}% and above: tight"), (LOOSE_BELOW, f"below {LOOSE_BELOW}%: loose")):
        ax.axhline(level, color=GREY, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.text(1.0, level, "  " + text, transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=GREY)
    high, low = util.idxmax(), util.idxmin()
    for year in sorted({high, low, util.index[-1]}):      # the highest, the lowest and the latest year
        dy = -11 if year == low else 11
        label_point(ax, mid_year([year])[0], util[year], f"{year}: {util[year]:.0f}%", dx=0, dy=dy, ha="center")
    ax.set_title("Rough utilization per year: wafers shipped ÷ capacity (%)", loc="left", fontsize=11, color=TEXT)
    ax.set_ylim(min(60, util.min() - 10), max(120, util.max() + 10))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))


def plot(yearly, annual, quarterly, ytd, path=FIG_PATH):
    """Three charts with the same time axis: growth split, utilization, capex ÷ revenue."""
    first = int(yearly.dropna(subset=["volume_pp"]).index[0])          # first year with a growth split
    last = int(yearly.dropna(subset=["utilization_pct"]).index[-1])    # last year with a condition
    end = ytd["year"] + 1 if ytd else last + 1
    labels = yearly.loc[first:last, "condition"].dropna()

    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 10.5), sharex=True)
    plot_split(top, yearly.loc[first:], ytd)
    plot_yearly_utilization(middle, yearly, first)
    plot_capex(bottom, annual, year_to_date(quarterly, annual))
    for ax in (top, middle, bottom):
        mark_years(ax, labels)
        style(ax)
    name_runs(top, labels)
    bottom.set_xlim(pd.Timestamp(f"{first}-01-01"), pd.Timestamp(f"{end}-01-01"))

    fig.suptitle(f"TSMC {first}–{last}: volume vs. price, tight vs. loose capacity, and capex",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.01,
             "Volume = change in wafers × the year before's revenue per wafer; price = change in revenue per wafer × "
             "this year's wafers.\n"
             "Revenue per wafer also moves with node mix, advanced packaging and the NT$ exchange rate, "
             "so \"price\" is not only price changes.\n"
             f"Grey: tight (rough utilization {TIGHT_AT}% or more). Lines: loose (below {LOOSE_BELOW}%). "
             "Dashed, hollow: capacity reported only as \"more than X\" (upper bound).\n"
             + (f"Outlined bars and hollow capex marker: {ytd['label']} against the same quarters a year earlier; "
                f"{ytd['year']} capacity is not reported yet." if ytd else ""),
             fontsize=8, color=GREY, va="bottom")
    fig.tight_layout(rect=(0, 0.075, 0.86, 0.97))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def join_years(series, fmt):
    """'2020 103%、2021 109%' for printing; '—' for an empty value."""
    return "、".join(f"{year} {'—' if pd.isna(value) else fmt.format(value)}" for year, value in series.items())


def print_split(yearly, by_quarter, ytd):
    """Part 1 of the printout: how much of revenue growth came from volume and from price."""
    full = yearly.dropna(subset=["revenue_ntd_bn", "wafers_k"])
    start, end = int(full.index[0]), int(full.index[-1])
    middle = (start + end) // 2
    print("一、營收成長拆成量和價（營收 = 出貨片數 × 每片平均營收）")
    for a, b in ((start, end), (start, middle), (middle, end)):
        r = long_run(yearly, a, b)
        print(f"  {a} → {b} 年：營收 {r['revenue']:.1f} 倍 = 出貨片數 {r['wafers']:.1f} 倍 × 每片營收 "
              f"{r['per_wafer']:.1f} 倍；約 {r['volume_share']:.0f}% 來自量、{r['price_share']:.0f}% 來自價")
    share = yearly["advanced_share_pct"]
    print(f"  7 奈米以下佔晶圓營收：{middle} 年 {share[middle]:.0f}% → {end} 年 {share[end]:.0f}%"
          "（每片營收變高，有很大一部分是賣更多先進製程，不全是漲價）")

    print("\n  每年跟前一年比（量 + 價 = 營收年增率；量和價的單位是百分點）")
    print("  年份   營收年增       量       價   7奈米以下  產能")
    for year, row in yearly.dropna(subset=["volume_pp"]).iterrows():
        advanced = "" if pd.isna(row["advanced_share_pct"]) else f"{row['advanced_share_pct']:.0f}%"
        print(f"  {year}   {row['revenue_growth_pct']:+6.1f}%   {row['volume_pp']:+6.1f}   {row['price_pp']:+6.1f}"
              f"   {advanced:>6}    {NAMES.get(row['condition'], '')}")

    print("\n  最近 4 季跟去年同一季比：")
    for quarter, row in by_quarter.dropna(subset=["volume_pp"]).tail(4).iterrows():
        print(f"  {quarter}：營收 {row['revenue_growth_pct']:+.1f}% = 量 {row['volume_pp']:+.1f} + 價 {row['price_pp']:+.1f}"
              f"（出貨片數 {row['wafer_growth_pct']:+.1f}%、每片營收 {row['per_wafer_growth_pct']:+.1f}%）")
    if ytd:
        row = ytd["split"]
        print(f"  {ytd['label']} 跟去年同期比：營收 {row['revenue_growth_pct']:+.1f}% = 量 {row['volume_pp']:+.1f} + "
              f"價 {row['price_pp']:+.1f}（出貨片數 {row['wafer_growth_pct']:+.1f}%、每片營收 {row['per_wafer_growth_pct']:+.1f}%）")


def print_conditions(yearly, quarterly):
    """Part 2 of the printout: the tight and loose years, with the numbers behind each one."""
    util = yearly["utilization_pct"].dropna()
    labels = yearly["condition"].dropna()
    rough = yearly.index[yearly["capacity_basis"].notna() & (yearly["capacity_basis"] != "exact")]
    print(f"\n二、產能吃緊或寬鬆（每年粗估利用率 {TIGHT_AT}% 以上算吃緊、低於 {LOOSE_BELOW}% 算寬鬆，其他算普通）")
    print(f"  {util.index[0]}–{util.index[-1]} 年利用率的中位數是 {util.median():.0f}%。{TIGHT_AT}% 代表出貨已經達到公布的產能；"
          f"{LOOSE_BELOW}% 大約比中位數低 {util.median() - LOOSE_BELOW:.0f} 個百分點")
    if len(rough):
        print(f"  {rough[0]} 年起產能只公布「超過 X」，算出來的利用率是上限：判斷寬鬆沒問題，判斷吃緊要再看出貨和價格")
    for wanted in ("tight", "loose"):
        print(f"  {NAMES[wanted]}：" + "、".join(span_name(a, b) for a, b in runs(labels, wanted)))

    print("\n  每個時期的依據：")
    for wanted in ("tight", "loose"):
        for first, last in runs(labels, wanted):
            years = yearly.loc[first:last]
            in_run = (quarterly.index.year >= first) & (quarterly.index.year <= last)
            by_quarter = quarterly.loc[in_run, "utilization_pct"].dropna()
            extreme = by_quarter.idxmax() if wanted == "tight" else by_quarter.idxmin()
            upper = "（上限）" if years.index.isin(rough).any() else ""
            print(f"  {NAMES[wanted]} {span_name(first, last)}")
            print(f"    利用率{upper}：{join_years(years['utilization_pct'], '{:.0f}%')}；"
                  f"{'最高' if wanted == 'tight' else '最低'}的一季 {quarter_name(extreme)} {by_quarter[extreme]:.0f}%")
            print(f"    出貨片數年增：{join_years(years['wafer_growth_pct'], '{:+.0f}%')}")
            if years["per_wafer_growth_pct"].notna().any():
                print(f"    每片營收年增：{join_years(years['per_wafer_growth_pct'], '{:+.0f}%')}")
            if years["capex_to_revenue_pct"].notna().any():
                after = yearly["capex_to_revenue_pct"].get(last + 1)
                tail = f"；之後一年 {last + 1} {after:.0f}%" if pd.notna(after) else ""
                print(f"    資本支出佔營收：{join_years(years['capex_to_revenue_pct'], '{:.0f}%')}{tail}")


def main():
    quarterly, annual = read_tables()
    share_by_quarter, share_by_year = advanced_share(quarterly)
    basics = ["revenue_ntd_bn", "wafers_k", "revenue_per_wafer_ntd_k"]

    yearly = annual[basics].join(split_growth(annual, 1)).join(share_by_year)
    yearly["utilization_pct"] = annual["utilization_pct"]
    yearly["capacity_basis"] = annual["capacity_basis"]
    yearly["condition"] = condition(yearly["utilization_pct"])
    yearly["capex_to_revenue_pct"] = annual["capex_to_revenue_pct"]
    yearly = yearly[yearly["wafers_k"].notna()]            # from 1997, the first year with shipments

    by_quarter = quarterly[basics].join(split_growth(quarterly, 4)).join(share_by_quarter)
    by_quarter["utilization_pct"] = quarterly["utilization_pct"]
    by_quarter = by_quarter.loc[quarterly["revenue_ntd_bn"].first_valid_index():, COLUMNS]

    ytd = year_to_date_split(quarterly)
    print_split(yearly, by_quarter, ytd)
    print_conditions(yearly, quarterly)

    os.makedirs(os.path.dirname(ANNUAL_OUT), exist_ok=True)
    yearly.round(3).to_csv(ANNUAL_OUT)
    by_quarter.round(3).to_csv(QUARTERLY_OUT)
    plot(yearly, annual, quarterly, ytd)
    print(f"\nSaved: {ANNUAL_OUT}")
    print(f"Saved: {QUARTERLY_OUT}")
    print(f"Saved: {FIG_PATH}")


if __name__ == "__main__":
    main()
