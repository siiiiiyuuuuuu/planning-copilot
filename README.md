# Semiconductor Demand & Capacity Planning

Forecasting TSMC's revenue and reading its capacity signals from public data: monthly revenue, quarterly operating data, capital spending and earnings calls. Each step is a small Python script that saves a table the next step reads.

## Results so far

### 1. Demand forecasting: 62-quarter out-of-sample backtest

Each quarter from 2011Q2 to 2026Q3 is forecast at the end of the quarter before, using only the monthly revenue reported by then.

| Method | MAPE | Bias |
|---|---:|---:|
| Same quarter last year | 15.9% | −13.6% |
| Average of the last 3 months | 8.5% | −3.7% |
| Trend + seasonal regression (last 5 years) | 11.0% | −1.6% |
| **Same quarter last year × latest 3-month growth (main)** | **8.1%** | **+0.1%** |
| Average of the main method and the 3-month average | 7.3% | −1.8% |

MAPE is the average absolute error as a share of actual revenue. Bias is the average signed error; a negative bias means the method forecast too low. The main method misses by 8.1% on average with almost no bias. The average of two methods has a lower MAPE but runs 1.8% low on average, so it is kept as a reference.

![Backtest: actual vs. forecast](figures/backtest_actual_vs_forecast.png)

### 2. Capacity signals

- Revenue = wafers shipped × revenue per wafer. From 2007 to 2025 revenue grew 11.8 times; 58% of that growth came from wafer volume and 42% from revenue per wafer (shares of log growth).
- Years are labeled tight (estimated utilization of 100% or more) or loose (below 85%) and read next to capital spending ÷ revenue: tight in 2020–2022, loose in 2023–2024.
- Since 2015 TSMC reports capacity only as "more than X", so utilization from 2015 on is an upper bound and is drawn dashed.

![Capacity signals](figures/tsmc_capacity_signals.png)

### 3. Management guidance vs. the model

For 2026Q1–Q3, TSMC's revenue guidance midpoint missed actual revenue by 2.1% on average, against 7.1% for the main method, which forecast too low in all three quarters. Guidance is converted to NT$ at the exchange rate it assumes, and it is only a benchmark: it is never fed into the model. For 2026Q4 the model forecasts NT$1,579 billion, below the guidance midpoint of NT$1,695 billion.

![Guidance vs. model](figures/guidance_vs_model.png)

### 4. Revenue by technology node

Each quarter's revenue is split by node share (2nm, 3nm, 5nm, 7nm, 16nm, 28nm, and 40nm and above as one group). Over the last 12 quarters (8 for 3nm), 68 node-quarters in all, last quarter's revenue missed by 8.4% on average, against 14.3% for same quarter last year × latest growth and 20.5% for same quarter last year, so it is the main forecast. A top-down reference, the total-revenue forecast × last quarter's node share, missed by 11.9% and runs higher for nodes whose share is still rising, such as 3nm.

![Revenue by node](figures/tsmc_node_revenue.png)

### 5. Earnings-call transcripts

`chunker.py` splits TSMC and MediaTek call transcripts and ASML's prepared remarks into chunks by speaker, after removing repeated headers and footers, page numbers and duplicate Chinese text. Each chunk keeps its company, quarter, section, speaker and page range. Twelve documents from 2025Q4 to 2026Q3 give 561 chunks.

## How to run

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
```

`download_data.sh` saves the source documents into `data/raw/<company>/` and lists them in `data/sources.csv`; anything it cannot fetch is printed with its link so it can be downloaded by hand. TSMC's monthly revenue file (`tsmc_historical_monthly_revenue.xlsx`) is downloaded by hand from TSMC investor relations into `data/raw/tsmc/`. The documents are copyrighted, so `data/raw/` and `data/processed/` are not in this repository.

Then run the scripts in this order. Each saves tables to `data/processed/` and charts to `figures/`:

```bash
python src/revenue.py              # monthly revenue since April 2006
python src/plot_revenue.py         # year-over-year growth chart
python src/baseline.py             # baseline forecasts
python src/backtest.py             # 62-quarter rolling backtest
python src/operating_data.py       # wafer shipments, capacity and node shares since 1997
python src/capex.py                # capital spending from management and annual reports
python src/operating_ratios.py     # capex ÷ revenue, revenue per wafer, estimated utilization
python src/capacity_signals.py     # volume vs. revenue per wafer, tight and loose years
python src/guidance.py             # guidance from four earnings calls
python src/guidance_compare.py     # guidance vs. model vs. actual
python src/node_demand.py          # revenue and next-quarter forecast by node
python src/chunker.py data/raw/tsmc/tsmc_2026Q3_transcript.pdf         # one document -> data/processed/<name>.jsonl
python src/spot_check.py data/processed/tsmc_2026Q3_transcript.jsonl   # print 10 random chunks to check by eye
```

## Notes

- All revenue is in NT$.
- TSMC rounds node shares to whole percents, so each quarter's shares are rescaled to add up to 100% before revenue is split.
