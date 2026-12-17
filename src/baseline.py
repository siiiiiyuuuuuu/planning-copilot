"""Three baseline forecasts for TSMC monthly revenue (planning AI, step 4).

- 去年同期 (seasonal naive): each future month = the same month last year.
- 近三個月平均 (3-month moving average): each future month = average of the last 3 months.
- 趨勢加季節 (trend + seasonal regression): fit log revenue on a time trend and
  month-of-year dummies over the last 5 years, then extend the fitted line.

All three functions only look at `history`, i.e. what was known at the forecast date.
The rolling backtest (next step) will call them again and again, one quarter at a time.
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


def forecast_table(revenue, origin):
    """Stand at `origin`, forecast the next quarter with all three methods, add actuals if known."""
    history = revenue[:origin]
    table = pd.concat([seasonal_naive(history), moving_average(history), trend_seasonal(history)], axis=1)
    table["實際"] = revenue.reindex(table.index)
    return table


def main():
    revenue = load()
    print(f"資料：{revenue.index[0]:%Y-%m} 到 {revenue.index[-1]:%Y-%m}，共 {len(revenue)} 個月")

    for origin in ["2026-06-01", "2026-09-01"]:
        table = forecast_table(revenue, pd.Timestamp(origin))
        print(f"\n站在 {origin[:7]} 底，預測接下來三個月（單位：十億台幣）")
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
