"""Rolling backtest of the three baseline forecasts (planning AI, step 4).

Stand at the end of a quarter, keep only the months that were known by then,
forecast the next quarter with each method, and write down what actually happened.
Then move forward one quarter and do it again, up to the latest quarter whose
three months have all been reported.

Input : data/processed/tsmc_monthly_revenue.csv
Output: data/processed/backtest_quarterly.csv  (one row per forecast quarter, NT$ million)

Run:  python src/backtest.py
"""
import pandas as pd

from baseline import HORIZON, TREND_WINDOW, future_months, load, moving_average, seasonal_naive, trend_seasonal

OUT_PATH = "data/processed/backtest_quarterly.csv"
MODELS = {"去年同期": seasonal_naive, "近三個月平均": moving_average, "趨勢加季節": trend_seasonal}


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


def main():
    revenue = load()
    table = backtest(revenue)
    table.to_csv(OUT_PATH)

    print(f"回測 {len(table)} 季：{table.index[0]} 到 {table.index[-1]}")
    print("每一季都只用「預測時點」那個月底以前的資料，預測接下來三個月的合計")

    shown = (table.drop(columns="預測時點") / 1000).round(1)
    print("\n最早 4 季（十億台幣）")
    print(shown.head(4).to_string())
    print("\n最近 8 季（十億台幣）")
    print(shown.tail(8).to_string())
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
