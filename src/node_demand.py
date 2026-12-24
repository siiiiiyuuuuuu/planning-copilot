"""Quarterly revenue by technology node, and a next-quarter forecast for each (planning AI, node demand).

Step 5 saved each node's share of TSMC's wafer revenue per quarter. This script:
1. Adds monthly revenue up into quarterly revenue.
2. Splits each quarter's revenue by node share. TSMC rounds every share to a whole percent, so each
   quarter's shares are first rescaled to add up to exactly 100%.
3. Puts the mature nodes (40nm and above) into one group: for a node with a 1-2% share, rounding
   alone can move its revenue by a quarter or more.
4. Forecasts every group's next quarter with step 4's methods worked on quarters, and backtests them
   over the last 12 quarters:
   - 去年同期加成長: same quarter last year x (last quarter / the same quarter a year before it)
   - 去年同期: same quarter last year
   - 上一季: last quarter (step 4's 3-month average, added up over a quarter)
   A group with no revenue a year earlier (2nm today) has no 去年同期, so its forecast falls back to 上一季.

Two cautions, printed with the results:
- The shares are of WAFER revenue, but the monthly figure is TOTAL revenue, which also includes
  non-wafer items such as advanced packaging and masks. Each node's revenue here is therefore somewhat
  too high; the split between nodes and their growth are what this step is for.
- Node shares come out with the quarterly results (about mid-month after a quarter ends), so each
  forecast stands just after that report, a few days later than step 4's total-revenue forecast.

This step gives revenue, not wafers; turning revenue into wafers is the next step.

Input : data/processed/tsmc_monthly_revenue.csv      (made by src/revenue.py)
        data/processed/tsmc_node_share_quarterly.csv  (made by src/operating_data.py)
Output: data/processed/tsmc_node_revenue_quarterly.csv  (NT$ billions per node group and quarter)
        data/processed/tsmc_node_forecast.csv           (next-quarter forecast and backtest misses)
        figures/tsmc_node_revenue.png

Run:  python src/node_demand.py
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw to a file, do not open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from baseline import load
from plot_revenue import GREY, TEXT, style

SHARE_PATH = "data/processed/tsmc_node_share_quarterly.csv"
REVENUE_OUT = "data/processed/tsmc_node_revenue_quarterly.csv"
FORECAST_OUT = "data/processed/tsmc_node_forecast.csv"
FIG_PATH = "figures/tsmc_node_revenue.png"
ORANGE = "#f47230"       # forecast color, as in figures/guidance_vs_model.png
BACKTEST_QUARTERS = 12   # the last 3 years
CHART_START = "2020Q1"

# Node groups, most advanced first. 10nm and 20nm stay in so every quarter adds up to the total,
# but neither has had revenue for years.
GROUPS = {
    "2nm": ["2nm"],
    "3nm": ["3nm"],
    "5nm": ["5nm"],
    "7nm": ["7nm"],
    "10nm/20nm": ["10nm", "20nm"],
    "16nm": ["16nm"],
    "28nm": ["28nm"],
    "40nm+": ["40/45nm", "65nm", "90nm-0.13um", "0.15um+"],
}
ADVANCED = ["2nm", "3nm", "5nm", "7nm"]   # 7nm and below
NAMES_ZH = {"10nm/20nm": "10、20nm", "40nm+": "40nm以上"}               # console names
LABELS = {"10nm/20nm": "10nm and 20nm", "40nm+": "40nm and above"}     # chart names (English)
MAIN = "去年同期加成長"


def quarterly_revenue(monthly):
    """Monthly revenue (NT$ million) -> quarterly revenue (NT$ billions), complete quarters only."""
    quarters = monthly.groupby(monthly.index.to_period("Q"))
    totals = quarters.sum() / 1000
    return totals[quarters.count() == 3]


def load_shares(path=SHARE_PATH):
    """Each node's share of wafer revenue (%), one row per quarter."""
    shares = pd.read_csv(path, index_col="quarter")
    shares.index = pd.PeriodIndex(shares.index, freq="Q")
    return shares


def node_revenue(total, shares):
    """Split each quarter's revenue by node share and add the nodes up into GROUPS (NT$ billions).

    Only quarters that have both revenue and shares are kept.
    """
    quarters = total.index.intersection(shares.index)
    share = shares.loc[quarters]
    share = share.div(share.sum(axis=1), axis=0)   # rescale each quarter to exactly 100%
    by_node = share.mul(total.loc[quarters], axis=0)
    return pd.DataFrame({name: by_node[nodes].sum(axis=1) for name, nodes in GROUPS.items()})


def q_seasonal_growth(history):
    """去年同期加成長: same quarter last year x (last quarter / the same quarter one year before it).

    `history` ends with the quarter before the target. NaN if any of the three quarters had no revenue.
    """
    if len(history) < 5:
        return np.nan
    year_ago, last, base = history.iloc[-4], history.iloc[-1], history.iloc[-5]
    if min(year_ago, last, base) <= 0:
        return np.nan
    return year_ago * last / base


def q_same_quarter_last_year(history):
    """去年同期: the same quarter one year before the target."""
    return history.iloc[-4] if len(history) >= 4 else np.nan


def q_last_quarter(history):
    """上一季: the quarter right before the target."""
    return history.iloc[-1]


METHODS = {"去年同期加成長": q_seasonal_growth, "去年同期": q_same_quarter_last_year,
           "上一季": q_last_quarter}


def backtest(series, quarters=BACKTEST_QUARTERS):
    """Forecast each of the last `quarters` quarters from the quarters before it.

    Returns one row per quarter with each method's miss (forecast / actual - 1). Quarters where a
    method has nothing to work with (no revenue a year earlier) or the actual is zero are left out,
    so every method is scored on the same quarters.
    """
    rows = []
    for target in series.index[-quarters:]:
        history = series[:target - 1]   # only the quarters reported before the target
        actual = series[target]
        forecasts = {name: method(history) for name, method in METHODS.items()}
        if actual <= 0 or any(pd.isna(value) for value in forecasts.values()):
            continue
        rows.append({"季度": target, **{name: value / actual - 1 for name, value in forecasts.items()}})
    return pd.DataFrame(rows, columns=["季度", *METHODS]).set_index("季度")


def next_quarter(revenue):
    """Each group's forecast for the quarter after the last one, the method used and its backtest."""
    target = revenue.index[-1] + 1
    rows = []
    for name in revenue.columns:
        series = revenue[name]
        if series.iloc[-1] <= 0:   # no revenue now (10nm, 20nm): nothing to forecast
            continue
        forecast, method = q_seasonal_growth(series), MAIN
        if pd.isna(forecast):
            forecast, method = q_last_quarter(series), "上一季（沒有去年同期）"
        misses = backtest(series)
        row = {"製程": name, "上一季營收": series.iloc[-1], "預測": forecast, "預測方法": method,
               "比上一季": forecast / series.iloc[-1] - 1, "回測季數": len(misses)}
        for m in METHODS:
            row[m + "平均誤差幅度"] = misses[m].abs().mean() if len(misses) else np.nan
        row[MAIN + "平均偏差"] = misses[MAIN].mean() if len(misses) else np.nan
        rows.append(row)
    return target, pd.DataFrame(rows).set_index("製程")


def year_on_year(revenue):
    """The latest quarter against the same quarter a year earlier, for groups with revenue in either."""
    last, year_ago = revenue.index[-1], revenue.index[-1] - 4
    now, before = revenue.loc[last], revenue.loc[year_ago]
    table = pd.DataFrame({"一年前": before, "最新一季": now,
                          "年增": (now / before - 1).where(before > 0),   # a brand-new node has no growth rate
                          "一年前佔比": before / before.sum(), "最新佔比": now / now.sum()})
    return last, year_ago, table[(now > 0) | (before > 0)]


def plot(revenue, forecast, target, yoy, path=FIG_PATH):
    """One small chart per node group: quarterly revenue (black) and the next quarter's forecast (orange)."""
    groups = list(forecast.index)
    nrows = int(np.ceil(len(groups) / 2))
    fig, axes = plt.subplots(nrows, 2, figsize=(11, 2.9 * nrows + 1.6), sharex=True)
    axes = axes.flatten()
    shown = revenue.loc[CHART_START:]
    dates = shown.index.to_timestamp()
    next_date = target.to_timestamp()
    last = revenue.index[-1]

    for ax, name in zip(axes, groups):
        values = shown[name]
        value = forecast.loc[name, "預測"]
        ax.plot(dates, values, color=TEXT, linewidth=1.6)
        ax.plot([dates[-1], next_date], [values.iloc[-1], value], color=ORANGE, linewidth=1.2, linestyle="--")
        ax.plot(next_date, value, "o", color=ORANGE, markersize=6)
        ax.annotate(f"{value:,.0f}", xy=(next_date, value), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT, annotation_clip=False)
        miss, naive = forecast.loc[name, MAIN + "平均誤差幅度"], forecast.loc[name, "上一季平均誤差幅度"]
        n = forecast.loc[name, "回測季數"]
        detail = (f"Backtest miss over {n} quarters: {miss:.0%} (last quarter alone: {naive:.0%})"
                  if pd.notna(miss) else "Too new to backtest; forecast = last quarter")
        share = yoy.loc[name, "最新佔比"]
        ax.set_title(f"{LABELS.get(name, name)}: {share:.0%} of {last} revenue\n{detail}",
                     loc="left", fontsize=9.5, color=TEXT)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))   # 1400 -> 1,400
        style(ax)
    for i in range(len(groups), len(axes)):
        axes[i].axis("off")
        axes[i - 2].tick_params(labelbottom=True)   # the chart above an empty slot gets its own dates

    advanced = [g for g in ADVANCED if g in yoy.index]
    now, before = yoy.loc[advanced, "最新佔比"].sum(), yoy.loc[advanced, "一年前佔比"].sum()
    direction = "up" if now > before else "down" if now < before else "unchanged"
    fig.suptitle(f"TSMC revenue by node: 7nm and below made up {now:.0%} in {last}, "
                 f"{direction} from {before:.0%} a year earlier", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.958, f"NT$ billions. Black line: quarterly revenue (total revenue × node share). "
             f"Orange dot: forecast for {target}, same quarter last year × latest growth.", fontsize=9, color=GREY)
    fig.text(0.01, 0.01,
             "TSMC gives node shares of wafer revenue, rounded to whole percents; total revenue also includes "
             "non-wafer items, so node revenue is somewhat overstated.\nEach panel has its own scale. "
             f"Backtest: the last {BACKTEST_QUARTERS} quarters; 'last quarter alone' means forecasting each quarter "
             "with the one before it.", fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.945))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def zh(names):
    """Group names as printed in the console."""
    return [NAMES_ZH.get(n, n) for n in names]


def main():
    pd.set_option("display.unicode.east_asian_width", True)  # line up Chinese column names
    total = quarterly_revenue(load())
    revenue = node_revenue(total, load_shares())
    if not np.allclose(revenue.sum(axis=1), total.loc[revenue.index]):
        raise ValueError("Node revenue does not add up to total revenue.")
    target, forecast = next_quarter(revenue)
    last, year_ago, yoy = year_on_year(revenue)

    os.makedirs(os.path.dirname(REVENUE_OUT), exist_ok=True)
    revenue.round(2).to_csv(REVENUE_OUT, index_label="quarter")
    forecast.to_csv(FORECAST_OUT)
    plot(revenue, forecast, target, yoy)

    print(f"各製程每季營收（十億台幣）＝ 總營收 × 各製程佔晶圓營收的比例（{revenue.index[0]} 到 {last}）")
    print("每季的佔比先調成加總 100%，所以各製程加起來剛好等於總營收（已檢查）")
    recent = revenue.tail(8)
    recent = recent.loc[:, (recent > 0).any()]       # leave out groups with no revenue in these quarters
    recent.columns = zh(recent.columns)
    print(recent.round(1).to_string())

    print(f"\n{last} 和一年前（{year_ago}）比")
    view = yoy.copy()
    view.index = zh(view.index)
    print(view.to_string(formatters={"一年前": "{:,.1f}".format, "最新一季": "{:,.1f}".format,
                                     "年增": lambda v: "新製程" if pd.isna(v) else f"{v:+.0%}",
                                     "一年前佔比": "{:.0%}".format, "最新佔比": "{:.0%}".format}))
    advanced = [g for g in ADVANCED if g in yoy.index]
    print(f"7nm 以下合計：佔比從 {yoy.loc[advanced, '一年前佔比'].sum():.0%} 變成 "
          f"{yoy.loc[advanced, '最新佔比'].sum():.0%}；40nm 以上的成熟製程佔比從 "
          f"{yoy.loc['40nm+', '一年前佔比']:.0%} 變成 {yoy.loc['40nm+', '最新佔比']:.0%}，"
          f"營收{yoy.loc['40nm+', '年增']:+.0%}")

    print(f"\n回測：最近 {BACKTEST_QUARTERS} 季，每一季都只用之前的季度預測（平均誤差幅度 = |預測 ÷ 實際 − 1| 的平均）")
    columns = ["回測季數", *[m + "平均誤差幅度" for m in METHODS], MAIN + "平均偏差"]
    view = forecast[columns].copy()
    view.index = zh(view.index)
    percent, signed = "{:.0%}".format, "{:+.0%}".format
    print(view.to_string(formatters={**{m + "平均誤差幅度": percent for m in METHODS}, MAIN + "平均偏差": signed},
                         na_rep="—"))
    tested = forecast[forecast["回測季數"] > 0]
    naive_better = (tested["上一季平均誤差幅度"] < tested[MAIN + "平均誤差幅度"]).sum()
    print(f"有回測的 {len(tested)} 個製程裡，有 {naive_better} 個是「上一季」比{MAIN}準。"
          "可能的原因：各製程的佔比每季都在移動（客戶往新製程搬），去年的季節變化不一定重演；")
    print(f"而且{MAIN}要用三季的數字相乘除，佔比四捨五入的誤差會被放大。下表的「上一季營收」就是「上一季」方法的預測")

    print(f"\n{target} 的預測（十億台幣；預測方法是{MAIN}，沒有去年同期的製程用上一季）")
    view = forecast[["上一季營收", "預測", "比上一季", "預測方法"]].copy()
    view.index = zh(view.index)
    print(view.to_string(formatters={"上一季營收": "{:,.1f}".format, "預測": "{:,.1f}".format,
                                     "比上一季": signed}))
    whole = q_seasonal_growth(total.loc[:last])
    bottom_up = forecast["預測"].sum()
    print(f"各製程預測加總 {bottom_up:,.1f}；直接預測總營收（同一個方法）{whole:,.1f}，差 {bottom_up / whole - 1:+.1%}")

    print("\n要注意：")
    print("  1. 佔比是佔「晶圓營收」，乘的是「總營收」（還包含先進封裝、光罩等），所以各製程營收會偏高一些；")
    print("     看的重點是製程之間的比例和成長")
    print("  2. 台積電的佔比四捨五入到整數 %，小製程的誤差很大，所以 40nm 以上合成一組")
    new = forecast.index[forecast["預測方法"] != MAIN]
    if len(new):
        print(f"  3. {'、'.join(zh(new))} 還沒有去年同期，先用上一季當預測；正在爬坡的製程，這樣很可能偏低")
    print("  4. 這裡算的是營收，不是片數；換成片數是下一步")

    print(f"\nSaved: {REVENUE_OUT}")
    print(f"Saved: {FORECAST_OUT}")
    print(f"Saved: {FIG_PATH}")


if __name__ == "__main__":
    main()
