"""Line up management guidance, the model's forecast and actual revenue (planning AI, step 6).

At each earnings call TSMC guides next quarter's revenue. For every guided quarter this script puts
three numbers side by side, all in NT$ billions:
- Guidance: the revenue range given at the call (US$ billions) times the exchange rate the guidance
  assumes, so it can sit next to monthly revenue, which TSMC reports in NT$.
- Model: step 4's main method, 去年同期加成長 (same quarter last year x latest growth). It stands at
  the end of the previous quarter and uses only the monthly revenue reported by then, the same
  information cut-off as the backtest.
- Actual: the quarter's three monthly revenue reports added up, once all three are out.

The guidance is only a yardstick: it is never fed into the model.

Input : data/processed/tsmc_guidance.csv        (made by src/guidance.py)
        data/processed/tsmc_monthly_revenue.csv  (made by src/revenue.py)
Output: data/processed/tsmc_guidance_vs_model.csv
        figures/guidance_vs_model.png

Run:  python src/guidance_compare.py
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw to a file, do not open a window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from baseline import HORIZON, load, seasonal_growth
from plot_revenue import BLUE, GREY, TEXT, style

GUIDANCE_PATH = "data/processed/tsmc_guidance.csv"
OUT_PATH = "data/processed/tsmc_guidance_vs_model.csv"
FIG_PATH = "figures/guidance_vs_model.png"
MODEL_NAME = "去年同期加成長"  # step 4's main method: nearly unbiased in the backtest (see backtest.py)
ORANGE = "#f47230"           # the model's color; guidance is BLUE and the actual is TEXT (near black)


def quarter_months(quarter):
    """'2026Q1' -> the first day of each of its three months (2026-01-01, 2026-02-01, 2026-03-01)."""
    start = pd.Period(quarter, freq="Q").start_time
    return pd.date_range(start, periods=HORIZON, freq="MS")


def model_forecast(revenue, quarter):
    """Forecast `quarter` the way the backtest does: stand at the month before it starts.

    Returns (the quarter's forecast total in NT$ million, the forecast month as 'YYYY-MM').
    """
    origin = quarter_months(quarter)[0] - pd.DateOffset(months=1)  # last month of the quarter before
    history = revenue[:origin]                                     # only the months reported by then
    return seasonal_growth(history).sum(), origin.strftime("%Y-%m")


def reported(revenue, quarter):
    """The quarter's monthly revenue reported so far (NT$ million), one value per month."""
    return revenue.reindex(quarter_months(quarter)).dropna()


def position(actual, low, high):
    """Where the actual landed against the guidance range ('' while the actual is unknown)."""
    if pd.isna(actual):
        return ""
    if actual > high:
        return "高於區間"
    if actual < low:
        return "低於區間"
    return "在區間內"


def closer(actual, guidance_miss, model_miss):
    """Which of the two came closer to the actual ('' while the actual is unknown)."""
    if pd.isna(actual):
        return ""
    return "指引" if abs(guidance_miss) < abs(model_miss) else "模型"


def compare(guidance, revenue):
    """One row per guided quarter (NT$ billions), with each forecast's miss against the actual."""
    rows = []
    for _, g in guidance.iterrows():
        quarter = g["target_quarter"]
        forecast, origin = model_forecast(revenue, quarter)
        months = reported(revenue, quarter)
        rows.append({
            "季度": quarter,
            "法說會日期": g["call_date"],
            "模型預測時點": origin,
            "指引低": g["revenue_low_usd_bn"] * g["fx_ntd_per_usd"],
            "指引中間值": g["revenue_mid_ntd_bn"],
            "指引高": g["revenue_high_usd_bn"] * g["fx_ntd_per_usd"],
            "模型預測": forecast / 1000,
            "實際": months.sum() / 1000 if len(months) == HORIZON else float("nan"),
            "已公布月數": len(months),
            "已公布合計": months.sum() / 1000,
        })
    table = pd.DataFrame(rows).set_index("季度")
    table["指引誤差"] = table["指引中間值"] / table["實際"] - 1   # negative = forecast too low
    table["模型誤差"] = table["模型預測"] / table["實際"] - 1
    table["實際和指引比"] = [position(a, low, high)
                       for a, low, high in zip(table["實際"], table["指引低"], table["指引高"])]
    table["比較準的"] = [closer(a, g, m) for a, g, m in zip(table["實際"], table["指引誤差"], table["模型誤差"])]
    return table


def summarize(table):
    """Average miss and lean of the guidance midpoint and of the model, over quarters with an actual."""
    done = table.dropna(subset=["實際"])
    return {
        "季數": len(done),
        "第一季": done.index[0],
        "最後一季": done.index[-1],
        "指引平均誤差幅度": done["指引誤差"].abs().mean(),
        "模型平均誤差幅度": done["模型誤差"].abs().mean(),
        "指引平均偏差": done["指引誤差"].mean(),
        "模型平均偏差": done["模型誤差"].mean(),
        "兩者每季都低估": bool((done["指引誤差"] < 0).all() and (done["模型誤差"] < 0).all()),
        "指引比較準的季數": int((done["比較準的"] == "指引").sum()),
        "高於指引上限的季數": int((done["實際和指引比"] == "高於區間").sum()),
    }


def label(ax, x, y, where):
    """Write a value next to its marker: 'left', 'right' or 'above'."""
    offsets = {"left": ((-9, 0), "right", "center"), "right": ((9, 0), "left", "center"),
               "above": ((0, 9), "center", "bottom")}
    (dx, dy), ha, va = offsets[where]
    ax.annotate(f"{y:,.0f}", xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=9, color=TEXT)


def plot(table, summary, path=FIG_PATH):
    """Per quarter: the guidance range with its midpoint (blue), the model (orange) and the actual (black)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    gap = 0.2   # the guidance sits left of the actual, the model right of it
    for i, (quarter, row) in enumerate(table.iterrows()):
        ax.vlines(i - gap, row["指引低"], row["指引高"], color=BLUE, linewidth=2.5)
        ax.plot(i - gap, row["指引中間值"], "o", color=BLUE, markersize=8)
        label(ax, i - gap, row["指引中間值"], "left")
        ax.plot(i + gap, row["模型預測"], "o", color=ORANGE, markersize=8)
        label(ax, i + gap, row["模型預測"], "right")
        if pd.notna(row["實際"]):
            ax.plot(i, row["實際"], "D", color=TEXT, markersize=8)
            label(ax, i, row["實際"], "above")
        else:
            ax.annotate("Actual not\nreported yet", xy=(i, row["指引高"]), xytext=(0, 12),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9, color=GREY)

    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(table.index)
    ax.set_xlim(-0.6, len(table) - 0.4)
    low = min(table["模型預測"].min(), table["指引低"].min())
    high = max(table["實際"].max(), table["指引高"].max())
    ax.set_ylim(low * 0.92, high * 1.06)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))  # 1400 -> 1,400
    style(ax)

    legend = [Line2D([0], [0], color=BLUE, linewidth=2.5, marker="o", markersize=7,
                     label="Guidance range and midpoint"),
              Line2D([0], [0], color=ORANGE, linestyle="none", marker="o", markersize=7,
                     label="Model: same quarter last year × latest growth"),
              Line2D([0], [0], color=TEXT, linestyle="none", marker="D", markersize=7, label="Actual")]
    ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=9)

    s = summary
    title = (f"Guidance midpoint was off by {s['指引平均誤差幅度']:.1%} on average, "
             f"the model by {s['模型平均誤差幅度']:.1%} ({s['第一季']}–{s['最後一季']})")
    subtitle = "TSMC quarterly revenue, NT$ billions"
    if s["兩者每季都低估"]:
        subtitle += "; both came in below the actual every quarter"
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.925, subtitle, ha="left", fontsize=10, color=GREY)
    fig.text(0.01, 0.01,
             "Guidance is given in US$ and converted at the exchange rate TSMC assumed, so exchange-rate moves "
             "also count as misses.\nThe model uses only the monthly revenue reported before the quarter began. "
             "A quarter's actual appears once its three monthly reports are out.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.06, 1, 0.91))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    pd.set_option("display.unicode.east_asian_width", True)  # line up Chinese column names
    guidance = pd.read_csv(GUIDANCE_PATH)
    revenue = load()
    table = compare(guidance, revenue)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    table.to_csv(OUT_PATH)
    summary = summarize(table)
    plot(table, summary)

    print("三方比較：管理層指引、模型預測、實際營收（十億台幣）")
    print("・指引：法說會給的下一季營收（美元）× 法說會假設的匯率")
    print(f"・模型：{MODEL_NAME}，站在上一季最後一個月，只用當時已公布的月營收（和步驟 4 的回測一樣）")
    print("・實際：那一季三個月的月營收加總，三個月都公布了才算")
    columns = ["法說會日期", "模型預測時點", "指引低", "指引中間值", "指引高", "模型預測", "實際"]
    print(table[columns].round(1).to_string())

    print("\n誤差 = 預測 ÷ 實際 − 1（負的代表低估）")
    misses = table.dropna(subset=["實際"])[["指引誤差", "模型誤差", "實際和指引比", "比較準的"]]
    signed = "{:+.1%}".format
    print(misses.to_string(formatters={"指引誤差": signed, "模型誤差": signed}))

    s = summary
    print(f"\n有實際數字的 {s['季數']} 季（{s['第一季']} 到 {s['最後一季']}）：")
    print(f"  指引中間值平均差 {s['指引平均誤差幅度']:.1%}，平均偏差 {s['指引平均偏差']:+.1%}")
    print(f"  模型平均差 {s['模型平均誤差幅度']:.1%}，平均偏差 {s['模型平均偏差']:+.1%}")
    print(f"  {s['季數']} 季裡有 {s['指引比較準的季數']} 季是指引比較準；"
          f"實際營收有 {s['高於指引上限的季數']} 季高於指引上限（用法說會假設的匯率換算）")

    for quarter, row in table[table["實際"].isna()].iterrows():
        left = HORIZON - row["已公布月數"]
        print(f"\n{quarter}：還差 {left} 個月的營收才知道實際數字（已公布 {row['已公布月數']} 個月，"
              f"合計 {row['已公布合計']:,.1f}）")
        if row["已公布月數"] > 0:
            print(f"  剩下 {left} 個月合計要在 {row['指引低'] - row['已公布合計']:,.1f} 到 "
                  f"{row['指引高'] - row['已公布合計']:,.1f} 之間，整季才會落在指引區間內")
        print(f"  模型（站在 {row['模型預測時點']}）預測 {row['模型預測']:,.1f}，指引中間值 {row['指引中間值']:,.1f}")

    print(f"\nSaved: {OUT_PATH}")
    print(f"Saved: {FIG_PATH}")


if __name__ == "__main__":
    main()
