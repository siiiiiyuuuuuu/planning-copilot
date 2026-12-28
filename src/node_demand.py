"""Quarterly revenue by technology node, and a next-quarter forecast for each (planning AI, node demand).

Step 5 saved each node's share of TSMC's wafer revenue per quarter. This script:
1. Adds monthly revenue up into quarterly revenue.
2. Splits each quarter's revenue by node share. TSMC rounds every share to a whole percent, so each
   quarter's shares are first rescaled to add up to exactly 100%.
3. Puts the mature nodes (40nm and above) into one group: for a node with a 1-2% share, rounding
   alone can move its revenue by a quarter or more.
4. Forecasts every group's next quarter and backtests four methods over the last 12 quarters:
   - 上一季: last quarter (step 4's 3-month average, added up over a quarter). This is the main
     forecast: a node's revenue moves little from one quarter to the next, so this simplest guess
     missed least for most groups.
   - 由上而下: next quarter's total-revenue forecast (去年同期加成長, step 4's main method) x the
     group's share of last quarter. Shown next to the main forecast: for a node whose share is still
     rising, 上一季 runs low because it leaves out growth.
   - 去年同期加成長: same quarter last year x (last quarter / the same quarter a year before it).
     Step 4's main method for total revenue, but per node it copies last year's change and multiplies
     three rounded numbers, so it missed more.
   - 去年同期: same quarter last year.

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
from plot_revenue import BLUE, GREY, TEXT, style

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
MAIN = "上一季"   # the main forecast for every node group (see the docstring)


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


def q_top_down(history, total_history):
    """由上而下: next quarter's total-revenue forecast x this group's share of last quarter.

    The total forecast is 去年同期加成長 on total revenue (step 4's main method). The share stays
    where it was last quarter, so every group grows at the company's pace.
    """
    total_forecast = q_seasonal_growth(total_history)
    return total_forecast * history.iloc[-1] / total_history.iloc[-1]


# Methods that need only the group's own past quarters. 由上而下 also needs total revenue, so
# forecasts() adds it separately.
NODE_METHODS = {"上一季": q_last_quarter, "去年同期加成長": q_seasonal_growth,
                "去年同期": q_same_quarter_last_year}
METHODS = [*NODE_METHODS, "由上而下"]


def forecasts(history, total_history):
    """Every method's forecast for the quarter right after `history`."""
    values = {name: method(history) for name, method in NODE_METHODS.items()}
    values["由上而下"] = q_top_down(history, total_history)
    return values


def backtest(series, total, quarters=BACKTEST_QUARTERS):
    """Forecast each of the last `quarters` quarters from the quarters before it.

    Returns one row per quarter with each method's miss (forecast / actual - 1). Quarters where a
    method has nothing to work with (no revenue a year earlier) or the actual is zero are left out,
    so every method is scored on the same quarters.
    """
    rows = []
    for target in series.index[-quarters:]:
        before = target - 1   # only the quarters reported before the target
        values = forecasts(series[:before], total[:before])
        actual = series[target]
        if actual <= 0 or any(pd.isna(value) for value in values.values()):
            continue
        rows.append({"季度": target, **{name: value / actual - 1 for name, value in values.items()}})
    return pd.DataFrame(rows, columns=["季度", *METHODS]).set_index("季度")


def next_quarter(revenue, total):
    """Each group's forecasts for the quarter after the last one, and every method's backtest misses.

    Returns the target quarter, one row per group, and all groups' backtest misses stacked together.
    """
    target = revenue.index[-1] + 1
    rows, all_misses = [], {}
    for name in revenue.columns:
        series = revenue[name]
        if series.iloc[-1] <= 0:   # no revenue now (10nm, 20nm): nothing to forecast
            continue
        values = forecasts(series, total)
        misses = backtest(series, total)
        all_misses[name] = misses
        row = {"製程": name, "預測": values[MAIN], "預測方法": MAIN, "由上而下": values["由上而下"],
               "去年同期加成長": values["去年同期加成長"], "回測季數": len(misses)}
        for m in METHODS:
            row[m + "平均誤差幅度"] = misses[m].abs().mean() if len(misses) else np.nan
        for m in [MAIN, "由上而下"]:
            row[m + "平均偏差"] = misses[m].mean() if len(misses) else np.nan
        rows.append(row)
    stacked = pd.concat(all_misses, names=["製程", "季度"])
    return target, pd.DataFrame(rows).set_index("製程"), stacked


def year_on_year(revenue):
    """The latest quarter against the same quarter a year earlier, for groups with revenue in either."""
    last, year_ago = revenue.index[-1], revenue.index[-1] - 4
    now, before = revenue.loc[last], revenue.loc[year_ago]
    table = pd.DataFrame({"一年前": before, "最新一季": now,
                          "年增": (now / before - 1).where(before > 0),   # a brand-new node has no growth rate
                          "一年前佔比": before / before.sum(), "最新佔比": now / now.sum()})
    return last, year_ago, table[(now > 0) | (before > 0)]


def plot(revenue, forecast, target, yoy, path=FIG_PATH):
    """One small chart per node group: quarterly revenue (black), the main forecast (orange dot)
    and the top-down forecast (blue ring)."""
    groups = list(forecast.index)
    nrows = int(np.ceil(len(groups) / 2))
    fig, axes = plt.subplots(nrows, 2, figsize=(11, 2.9 * nrows + 1.8), sharex=True)
    axes = axes.flatten()
    shown = revenue.loc[CHART_START:]
    dates = shown.index.to_timestamp()
    next_date = target.to_timestamp()
    last = revenue.index[-1]

    for ax, name in zip(axes, groups):
        values = shown[name]
        main, top_down = forecast.loc[name, "預測"], forecast.loc[name, "由上而下"]
        ax.plot(dates, values, color=TEXT, linewidth=1.6)
        ax.plot([dates[-1], next_date], [values.iloc[-1], main], color=ORANGE, linewidth=1.2, linestyle="--")
        ax.plot(next_date, top_down, "o", markerfacecolor="none", markeredgecolor=BLUE,
                markeredgewidth=1.5, markersize=9)
        ax.plot(next_date, main, "o", color=ORANGE, markersize=6)
        # Values to the right of the markers: the higher one a little up, the lower one a little
        # down, so the two labels don't overlap when the forecasts are close.
        shift = 7 if top_down >= main else -7
        ax.annotate(f"{main:,.0f}", xy=(next_date, main), xytext=(9, -shift), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT, annotation_clip=False)
        ax.annotate(f"{top_down:,.0f}", xy=(next_date, top_down), xytext=(9, shift),
                    textcoords="offset points", va="center", fontsize=9, color=GREY, annotation_clip=False)
        n = forecast.loc[name, "回測季數"]
        if n:
            last_q, top = forecast.loc[name, MAIN + "平均誤差幅度"], forecast.loc[name, "由上而下平均誤差幅度"]
            detail = f"Backtest miss over {n} quarters: last quarter {last_q:.0%}, top-down {top:.0%}"
        else:
            detail = "Too new to backtest"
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
    fig.text(0.01, 0.962,
             "NT$ billions. Black line: quarterly revenue (total revenue × node share).\n"
             f"Forecasts for {target}: orange dot = last quarter (the main forecast); blue ring = top-down "
             "(total-revenue forecast × last quarter's share).", va="top", fontsize=9, color=GREY)
    fig.text(0.01, 0.01,
             "TSMC gives node shares of wafer revenue, rounded to whole percents; total revenue also includes "
             "non-wafer items, so node revenue is somewhat overstated.\nEach panel has its own scale. "
             f"Backtest: the last {BACKTEST_QUARTERS} quarters, each forecast made only from the quarters before it.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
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
    target, forecast, misses = next_quarter(revenue, total.loc[revenue.index])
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
    columns = ["回測季數", *[m + "平均誤差幅度" for m in METHODS], MAIN + "平均偏差", "由上而下平均偏差"]
    view = forecast[columns].copy()
    view.index = zh(view.index)
    percent, signed = "{:.0%}".format, "{:+.0%}".format
    print(view.to_string(formatters={**{m + "平均誤差幅度": percent for m in METHODS},
                                     MAIN + "平均偏差": signed, "由上而下平均偏差": signed}, na_rep="—"))
    pooled = misses.abs().mean()
    print(f"全部製程一起算（{len(misses)} 個製程季度）："
          + "、".join(f"{m} {pooled[m]:.1%}" for m in METHODS))
    print(f"所以主要預測用「{MAIN}」：各製程的營收一季和一季之間變化不大，最簡單的猜法反而最準。")
    print("「去年同期加成長」在總營收是主要方法，拆到各製程卻比較差：它照抄去年同一時間的變化，")
    print("而且要用三季的數字相乘除，佔比四捨五入的誤差會被放大。")

    print(f"\n{target} 的預測（十億台幣）")
    view = forecast[["預測", "由上而下", "去年同期加成長"]].copy()
    view.columns = ["上一季（主要）", "由上而下（參考）", "去年同期加成長"]
    view["一年前佔比"] = yoy.loc[forecast.index, "一年前佔比"]
    view["最新佔比"] = yoy.loc[forecast.index, "最新佔比"]
    view.index = zh(view.index)
    number = "{:,.1f}".format
    print(view.to_string(formatters={"上一季（主要）": number, "由上而下（參考）": number,
                                     "去年同期加成長": number, "一年前佔比": percent, "最新佔比": percent},
                         na_rep="—"))
    rising = [g for g in forecast.index if yoy.loc[g, "最新佔比"] > yoy.loc[g, "一年前佔比"]]
    if rising:
        print(f"{'、'.join(zh(rising))} 的佔比比一年前高，還在成長；「上一季」沒把成長算進去，很可能偏低，"
              "這幾個可以參考「由上而下」")
    whole = q_seasonal_growth(total.loc[:last])
    print(f"加總：上一季 {forecast['預測'].sum():,.1f}（等於假設總營收不變）；"
          f"由上而下 {forecast['由上而下'].sum():,.1f}（等於總營收的預測 {whole:,.1f}）")

    print("\n要注意：")
    print("  1. 佔比是佔「晶圓營收」，乘的是「總營收」（還包含先進封裝、光罩等），所以各製程營收會偏高一些；")
    print("     看的重點是製程之間的比例和成長")
    print("  2. 台積電的佔比四捨五入到整數 %，小製程的誤差很大，所以 40nm 以上合成一組")
    print("  3. 回測只有 8 到 12 季，換一段時間，哪個方法比較準可能會不一樣")
    print("  4. 這裡算的是營收，不是片數；換成片數是下一步")

    print(f"\nSaved: {REVENUE_OUT}")
    print(f"Saved: {FORECAST_OUT}")
    print(f"Saved: {FIG_PATH}")


if __name__ == "__main__":
    main()
