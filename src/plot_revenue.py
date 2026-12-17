"""Add year-over-year growth to TSMC's monthly revenue and draw the charts.

Input : data/processed/tsmc_monthly_revenue.csv   (made by src/revenue.py)
Output: data/processed/tsmc_monthly_revenue_yoy.csv
        figures/tsmc_monthly_revenue.png

Run:  python src/plot_revenue.py
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw to a file, do not open a window
import matplotlib.pyplot as plt
import pandas as pd

IN_PATH = "data/processed/tsmc_monthly_revenue.csv"
OUT_PATH = "data/processed/tsmc_monthly_revenue_yoy.csv"
FIG_PATH = "figures/tsmc_monthly_revenue.png"

BLUE = "#257de0"
TEXT = "#191919"
GREY = "#666666"
GRID = "#e6e6e6"


def load(path):
    """Read the clean monthly table and make sure no month is missing."""
    df = pd.read_csv(path, parse_dates=["date"])
    expected = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
    if len(expected) != len(df):
        raise ValueError("Some months are missing, so a 12-row shift would be wrong.")
    return df


def add_yoy(df):
    """YoY % = this month / same month last year - 1."""
    df = df.copy()
    last_year = df["revenue"].shift(12)
    df["yoy_pct"] = (df["revenue"] / last_year - 1) * 100
    return df


def style(ax):
    """Quiet axes: no box, light horizontal grid."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY, length=0, labelsize=9)


def plot(df, path):
    """Two charts on one page: revenue level on top, YoY growth below."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    billions = df["revenue"] / 1000
    top.plot(df["date"], billions, color=BLUE, linewidth=2)
    top.set_title("TSMC monthly revenue (NT$ billions)",
                  loc="left", fontsize=12, color=TEXT)
    top.set_ylim(bottom=0)
    last = df.iloc[-1]
    top.annotate(f"{last['date']:%b %Y}: {last['revenue'] / 1000:,.0f}",
                 xy=(last["date"], last["revenue"] / 1000),
                 xytext=(-8, 0), textcoords="offset points",
                 ha="right", va="center", fontsize=9, color=TEXT)
    style(top)

    yoy = df.dropna(subset=["yoy_pct"])
    bottom.bar(yoy["date"], yoy["yoy_pct"], width=22, color=BLUE)
    bottom.axhline(0, color=GREY, linewidth=0.8)
    bottom.set_title("Year-over-year growth (%)",
                     loc="left", fontsize=12, color=TEXT)
    style(bottom)

    fig.text(0.01, 0.01,
             "Source: TSMC historical monthly revenue (consolidated). "
             "YoY compares each month with the same month one year earlier.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    df = add_yoy(load(IN_PATH))

    print("Last 12 months (revenue in NT$ millions)")
    recent = df.tail(12).copy()
    recent["date"] = recent["date"].dt.strftime("%Y-%m")
    print(recent.round({"yoy_pct": 1}).to_string(index=False))

    df.to_csv(OUT_PATH, index=False)
    plot(df, FIG_PATH)
    print("\nSaved:", OUT_PATH)
    print("Saved:", FIG_PATH)


if __name__ == "__main__":
    main()
