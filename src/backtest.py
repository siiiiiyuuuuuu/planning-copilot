"""Rolling backtest of the baseline forecasts (planning AI, step 4).

Stand at the end of a quarter, keep only the months that were known by then,
forecast the next quarter with each method, and write down what actually happened.
Then move forward one quarter and do it again, up to the latest quarter whose
three months have all been reported. Finally, measure how far off each method was
and draw actual vs. forecast.

The later steps use one method, MAIN (去年同期加成長). 兩者平均 misses a little less on average but
runs low over the years, while MAIN is nearly unbiased; in capacity planning, a forecast that keeps
running low is the costlier mistake. The note printed at the end shows both numbers.

Input : data/processed/tsmc_monthly_revenue.csv
Output: data/processed/backtest_quarterly.csv  (one row per forecast quarter, NT$ million, with errors)
        figures/backtest_actual_vs_forecast.png

Run:  python src/backtest.py
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw to a file, do not open a window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from baseline import (HORIZON, TREND_WINDOW, combined, future_months, load, moving_average,
                      seasonal_growth, seasonal_naive, trend_seasonal)
from plot_revenue import BLUE, GREY, TEXT, style

OUT_PATH = "data/processed/backtest_quarterly.csv"
FIG_PATH = "figures/backtest_actual_vs_forecast.png"
MODELS = {"去年同期": seasonal_naive, "近三個月平均": moving_average, "趨勢加季節": trend_seasonal,
          "去年同期加成長": seasonal_growth, "兩者平均": combined}
RECENT = 20  # the last 5 years = 20 quarters
MAIN = "去年同期加成長"   # the method the later steps use (see the note printed at the end)

# The chart uses English (matplotlib's default font has no Chinese characters).
LABELS = {"去年同期": "Same quarter last year", "近三個月平均": "Last 3 months' average",
          "趨勢加季節": "Trend + seasonal regression", "去年同期加成長": "Same quarter last year × latest growth",
          "兩者平均": "Average of the 3-month average and last year × growth"}


def forecast_origins(revenue):
    """Quarter-end months to forecast from.

    Start once 5 years of data exist (the trend + seasonal model fits on 60 months),
    stop at the last quarter-end whose next three months have all been reported.
    """
    first = revenue.index[0] + pd.DateOffset(months=TREND_WINDOW - 1)
    last = revenue.index[-1] - pd.DateOffset(months=HORIZON)
    months = revenue[first:last].index
    return months[months.month % 3 == 0]


def backtest(revenue):
    """One row per quarter: what each method forecast at the time, and the actual total."""
    rows = []
    for origin in forecast_origins(revenue):
        history = revenue[:origin]          # only the months known at the forecast date
        target = future_months(history)     # the next three months = the quarter being forecast
        row = {"季度": target[0].to_period("Q"), "預測時點": origin.strftime("%Y-%m")}
        for name, model in MODELS.items():
            row[name] = model(history).sum()
        row["實際"] = revenue[target].sum()
        rows.append(row)
    return pd.DataFrame(rows).set_index("季度")


def add_errors(table):
    """Add one error column per method: forecast / actual - 1 (negative = forecast too low)."""
    table = table.copy()
    for name in MODELS:
        table[name + "誤差"] = table[name] / table["實際"] - 1
    return table


def summarize(table, recent=RECENT):
    """One row per method: average miss, recent miss, which way it leans, worst miss, how often it was closest."""
    closest = table[[name + "誤差" for name in MODELS]].abs().idxmin(axis=1)  # each quarter: smallest miss
    rows = []
    for name in MODELS:
        error = table[name + "誤差"]
        rows.append({
            "方法": name,
            "平均誤差幅度": error.abs().mean(),
            "近5年平均誤差幅度": error.tail(recent).abs().mean(),
            "平均偏差": error.mean(),
            "最大低估": error.min(),
            "最大低估的季度": str(error.idxmin()),
            "最準的季數": (closest == name + "誤差").sum(),
        })
    return pd.DataFrame(rows).set_index("方法")


def plot(table, summary, path=FIG_PATH):
    """One small chart per method: actual quarterly revenue (black) against that method's forecast (blue)."""
    dates = table.index.to_timestamp()      # quarter -> its first day, for the x-axis
    actual = table["實際"] / 1000           # NT$ billions
    fig, axes = plt.subplots(len(MODELS), 1, figsize=(10, 2.5 * len(MODELS) + 1.5), sharex=True, sharey=True)

    for ax, name in zip(axes, MODELS):
        forecast = table[name] / 1000
        lines = [("Actual", actual, TEXT), ("Forecast", forecast, BLUE)]
        for label, values, color in lines:
            ax.plot(dates, values, color=color, linewidth=1.6)
            ax.plot(dates[-1], values.iloc[-1], "o", color=color, markersize=4.5)
            ax.annotate(f"{label} {values.iloc[-1]:,.0f}", xy=(dates[-1], values.iloc[-1]),
                        xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=9, color=TEXT, annotation_clip=False)
        miss = summary.loc[name, "平均誤差幅度"]
        recent = summary.loc[name, "近5年平均誤差幅度"]
        ax.set_title(f"{LABELS[name]}: off by {miss:.1%} on average ({recent:.1%} in the last 5 years)",
                     loc="left", fontsize=11, color=TEXT)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))  # 1400 -> 1,400
        style(ax)

    fig.suptitle(f"TSMC next-quarter revenue, forecast vs. actual, {table.index[0]}–{table.index[-1]} "
                 "(NT$ billions)", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.01,
             "Each forecast uses only the monthly revenue reported up to the end of the previous quarter. "
             "Off by = |forecast − actual| ÷ actual, averaged over quarters.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 0.88, 0.97))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    pd.set_option("display.unicode.east_asian_width", True)  # line up Chinese column names
    revenue = load()
    table = add_errors(backtest(revenue))
    table.to_csv(OUT_PATH)
    summary = summarize(table)
    plot(table, summary)

    print(f"回測 {len(table)} 季：{table.index[0]} 到 {table.index[-1]}")
    print("每一季都只用「預測時點」那個月底以前的資料，預測接下來三個月的合計")

    print("\n最近 8 季（十億台幣）")
    print((table[[*MODELS, "實際"]] / 1000).round(1).tail(8).to_string())

    print("\n每個方法的誤差（誤差 = 預測 ÷ 實際 − 1，負的代表低估）")
    percent = "{:.1%}".format
    signed = "{:+.1%}".format
    print(summary.to_string(formatters={"平均誤差幅度": percent, "近5年平均誤差幅度": percent,
                                        "平均偏差": signed, "最大低估": signed}))

    s = summary
    print(f"\n後面的步驟用的主要方法是「{MAIN}」：")
    print(f"  「兩者平均」平均誤差幅度 {s.loc['兩者平均', '平均誤差幅度']:.1%}，比「{MAIN}」的 "
          f"{s.loc[MAIN, '平均誤差幅度']:.1%} 小，但平均偏差 {s.loc['兩者平均', '平均偏差']:+.1%}，長期偏低；")
    print(f"  「{MAIN}」平均偏差 {s.loc[MAIN, '平均偏差']:+.1%}，幾乎不偏。做產能規劃時，一直低估會讓產能不夠，"
          "比平均多差一點更麻煩，所以主要方法不換。")
    print("  另外，兩個方法錯的方向相反時，取平均會互相抵掉一部分；錯的方向一樣時（例如需求加速時都低估），取平均也救不了。")

    print(f"\nSaved: {OUT_PATH}")
    print(f"Saved: {FIG_PATH}")


if __name__ == "__main__":
    main()
