"""Baseline forecasts for TSMC monthly revenue (planning AI, step 4).

- 去年同期 (seasonal naive): each future month = the same month last year.
- 近三個月平均 (3-month moving average): each future month = average of the last 3 months.
- 趨勢加季節 (trend + seasonal regression): fit log revenue on a time trend and
  month-of-year dummies over the last 5 years, then extend the fitted line.
- 去年同期加成長 (seasonal naive with growth): the same month last year, scaled by
  how much the latest 3 months grew over the same 3 months a year earlier.
- 兩者平均 (combination): the average of 去年同期加成長 and 近三個月平均.

All functions only look at `history`, i.e. what was known at the forecast date.
The rolling backtest (backtest.py) calls them again and again, one quarter at a time.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

DATA_PATH = "data/processed/tsmc_monthly_revenue.csv"
HORIZON = 3   # forecast the next quarter = 3 months
WINDOW = 3    # months averaged by the moving average
TREND_WINDOW = 60  # months used to fit the trend + seasonal regression (5 years)


def load(path=DATA_PATH):
    """Read the cleaned table and return revenue (NT$ million) indexed by month."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")["revenue"].asfreq("MS")


def future_months(history, horizon=HORIZON):
    """The `horizon` months right after the last month in history."""
    start = history.index[-1] + pd.DateOffset(months=1)
    return pd.date_range(start, periods=horizon, freq="MS")


def seasonal_naive(history, horizon=HORIZON):
    """去年同期: forecast each future month with the same month one year earlier."""
    months = future_months(history, horizon)
    values = [history[m - pd.DateOffset(years=1)] for m in months]
    return pd.Series(values, index=months, name="去年同期")


def moving_average(history, horizon=HORIZON, window=WINDOW):
    """近三個月平均: forecast every future month with the average of the last `window` months."""
    months = future_months(history, horizon)
    level = history.iloc[-window:].mean()
    return pd.Series(level, index=months, name="近三個月平均")


def features(dates, start):
    """Regression inputs: a trend (months since `start`) and a 0/1 column for each calendar month.

    January is the base month, so each month column means "how much higher or lower than January".
    """
    month = pd.Categorical(dates.month, categories=range(1, 13))
    X = pd.get_dummies(month, prefix="m", drop_first=True, dtype=int)
    X.insert(0, "trend", np.asarray((dates.year - start.year) * 12 + (dates.month - start.month)))
    return X


def trend_seasonal(history, horizon=HORIZON, window=TREND_WINDOW):
    """趨勢加季節: regress log revenue on trend + month dummies over the last `window` months."""
    recent = history.iloc[-window:]
    start = recent.index[0]
    model = LinearRegression().fit(features(recent.index, start), np.log(recent))
    months = future_months(history, horizon)
    forecast = np.exp(model.predict(features(months, start)))
    return pd.Series(forecast, index=months, name="趨勢加季節")


def seasonal_growth(history, horizon=HORIZON, window=WINDOW):
    """去年同期加成長: the same months last year, scaled by the latest year-over-year growth.

    Growth = the last 3 months / the same 3 months one year earlier. For the quarter total
    this is the same as: last quarter x (last year's change from that quarter to the next),
    so it keeps last year's seasonal pattern but starts from today's level.
    """
    recent = history.iloc[-window:]                                # the last 3 months
    year_before = history[recent.index - pd.DateOffset(years=1)]   # the same 3 months one year earlier
    growth = recent.sum() / year_before.sum()
    return (seasonal_naive(history, horizon) * growth).rename("去年同期加成長")


def combined(history, horizon=HORIZON):
    """兩者平均: the average of 去年同期加成長 and 近三個月平均, month by month.

    When the two methods miss in opposite directions, the misses partly cancel. When both miss the
    same way (both only look backwards, so both run low when demand speeds up), averaging can't help.
    """
    both = pd.concat([seasonal_growth(history, horizon), moving_average(history, horizon)], axis=1)
    return both.mean(axis=1).rename("兩者平均")


def forecast_table(revenue, origin):
    """Stand at `origin`, forecast the next quarter with every method, add actuals if known."""
    history = revenue[:origin]
    table = pd.concat([seasonal_naive(history), moving_average(history), trend_seasonal(history),
                       seasonal_growth(history), combined(history)], axis=1)
    table["實際"] = revenue.reindex(table.index)
    return table


def main():
    revenue = load()
    print(f"資料：{revenue.index[0]:%Y-%m} 到 {revenue.index[-1]:%Y-%m}，共 {len(revenue)} 個月")

    quarter_ends = revenue.index[revenue.index.month % 3 == 0]   # Mar, Jun, Sep, Dec
    for origin in quarter_ends[-2:]:   # the last two quarter-ends with data: one checkable, one ahead
        table = forecast_table(revenue, origin)
        print(f"\n站在 {origin:%Y-%m} 底，預測接下來三個月（單位：十億台幣）")
        shown = (table / 1000).round(1)
        shown.index = shown.index.strftime("%Y-%m")
        print(shown.to_string())

        if table["實際"].notna().all():
            actual = table["實際"].sum()
            for name in table.columns.drop("實際"):
                error = table[name].sum() / actual - 1
                print(f"  整季合計 {name}：{table[name].sum() / 1000:,.1f}，實際 {actual / 1000:,.1f}，誤差 {error:+.1%}")
        else:
            print("  這一季還沒結束，等實際數字出來才能算整季誤差")


if __name__ == "__main__":
    main()
