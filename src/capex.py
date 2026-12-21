"""Collect TSMC's capital expenditures from its PDF reports (planning AI, step 5).

Capex is not in the historical operating data file, so it is read from the reports in data/raw/tsmc/:
- tsmc_YYYYQn_management_report.pdf: the cash flow table gives this quarter, last quarter and the
  same quarter a year earlier (NT$ billions); a 4Q report also gives this year and last year;
  section V gives this year's quarters in US$ billions.
- tsmc_YYYY_annual_report.pdf: the "Major Capital Expenditure" table gives this year and last year
  (2013 and later reports) or four years (2007-2011 reports), in NT$ thousands. Some reports also
  say how much annual capacity grew that year.
The same number often appears in several reports; the checks make sure they agree.

Output: data/processed/tsmc_capex_quarterly.csv  (quarter, NT$ billions, US$ billions)
        data/processed/tsmc_capex_annual.csv     (year, NT$ billions, US$ billions, capacity added)

Run:  python src/capex.py
"""
import glob
import os
import re

import pandas as pd
import pymupdf

RAW_DIR = "data/raw/tsmc"
QUARTERLY_PATH = "data/processed/tsmc_capex_quarterly.csv"
ANNUAL_PATH = "data/processed/tsmc_capex_annual.csv"
FIRST_YEAR = 2007   # first full year of the monthly revenue data (it starts in April 2006)

NUMBER = re.compile(r"\(?[\d,]+(\.\d+)?\)?")              # 356.91, (1,272.41), 1,272,410,529
QUARTER = re.compile(r"[1-4]Q\d{2}")                       # 4Q25
YEAR = re.compile(r"(19|20)\d{2}")                         # 2025
HEADER = re.compile(r"\(in (NT|US)\$ billions\)", re.IGNORECASE)
ROW = re.compile(r"^(?:\S+ )?(Production|R&D|Others|Total)\b")   # table rows; one stray word allowed before
CAPACITY = re.compile(r"capacity increased by approximately ([\d.]+) million 12-inch\s+"
                      r"equivalent wafers in (\d{4})", re.IGNORECASE)

pymupdf.TOOLS.mupdf_display_errors(False)   # these PDFs trigger harmless repair warnings


def page_lines(page, tolerance=2.5, x_range=None):
    """Text of a page as lines, rebuilt from word positions so that a table row stays on one line.

    With x_range=(left, right), only the words that start inside that range are used.
    """
    words = page.get_text("words")
    if x_range:
        words = [w for w in words if x_range[0] <= w[0] < x_range[1]]
    words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines, current, current_y = [], [], None
    for word in words:
        y = (word[1] + word[3]) / 2              # middle of the word, top to bottom
        if current and abs(y - current_y) > tolerance:
            lines.append(current)
            current = []
        if not current:
            current_y = y
        current.append(word)
    if current:
        lines.append(current)
    return [" ".join(w[4] for w in sorted(line, key=lambda w: w[0])) for line in lines]


def to_value(token):
    """'(1,272.41)' -> 1272.41. Cash spent is shown in parentheses; we keep it positive."""
    return float(token.strip("()").replace(",", ""))


def to_label(token):
    """'4Q25' -> '2025Q4', '2025' -> '2025', anything else -> None."""
    if QUARTER.fullmatch(token):
        yy = int(token[2:])
        return f"{1900 + yy if yy >= 90 else 2000 + yy}Q{token[0]}"
    if YEAR.fullmatch(token):
        return token
    return None


def to_number(token):
    """A number token -> its value, anything else -> None."""
    return to_value(token) if NUMBER.fullmatch(token) else None


def leading(tokens, convert):
    """Convert tokens from the start until one does not fit. Text after a table row is ignored."""
    out = []
    for token in tokens:
        value = convert(token)
        if value is None:
            break
        out.append(value)
    return out


def runs(tokens, convert):
    """Groups of tokens that convert and stand next to each other: 'a 1 2 b 3' -> [[1, 2], [3]]."""
    groups, current = [], []
    for token in tokens:
        value = convert(token)
        if value is None:
            if current:
                groups.append(current)
            current = []
        else:
            current.append(value)
    if current:
        groups.append(current)
    return groups


def to_year(token):
    """'2025' -> '2025', anything else -> None."""
    return token if YEAR.fullmatch(token) else None


def from_management_report(path):
    """Every 'Capital Expenditures' row, matched with the period labels of the table header above it."""
    records = []
    name = os.path.basename(path)
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            labels, currency = [], None
            for line in page_lines(page):
                header = HEADER.match(line)
                if header:                       # e.g. "(In NT$ billions) 4Q25 3Q25 4Q24 ..."
                    currency = header.group(1)
                    labels = leading(line[header.end():].split(), to_label)
                    continue
                if line.startswith("Capital Expenditures"):
                    values = leading(line[len("Capital Expenditures"):].split(), to_number)
                    for label, value in zip(labels, values):
                        records.append({"period": label, "currency": currency, "value": value,
                                        "complete": True, "source": f"{name} p{page_no}"})
    return records


def read_capex_table(lines):
    """Read the capex table from the lines under its heading.

    Every row has the total over all years, then one number per year (NT$ thousands).
    - 2013 and later reports: this year and last year, and a 'Total' row.
    - 2007 to 2011 reports: four years. The 2011 report has 'Others' and 'Total' rows; the 2007 and
      2009 reports only list production equipment and R&D equipment, so adding them up leaves out
      'Others' (0.5% to 1.2% of the total in 2008-2011).
    Returns {year: NT$ thousands} and whether the numbers are complete.
    """
    years, rows = [], {}
    for line in lines:
        tokens = line.split()
        year_groups = [g for g in runs(tokens, to_year) if len(g) >= 2]
        if not years and year_groups:             # the column header, e.g. "2025 2024" or "2008 2009 2010 2011"
            years = year_groups[0]
            continue
        label = ROW.match(line)
        if not (years and label):
            continue
        groups = [g for g in runs(tokens, to_number) if len(g) >= len(years) + 1]
        if not groups:
            continue
        values = groups[0][:len(years) + 1]
        if abs(values[0] - sum(values[1:])) > len(years):
            continue                              # does not add up: not a row of this table
        rows[label.group(1)] = dict(zip(years, values[1:]))
        if label.group(1) == "Total":
            break
    if "Total" in rows:
        return rows["Total"], True
    if rows:
        return {y: sum(row[y] for row in rows.values()) for y in years}, "Others" in rows
    return {}, False


def heading_half(page):
    """On a two-page spread, the half (left, right) that holds the capex heading; None otherwise.

    Many annual reports put two pages side by side, so a line can run from the table into the other
    page ("... 285,585,579 Industry"). Reading only the half with the table keeps the rows clean.
    """
    rect = page.rect
    if rect.width <= rect.height:
        return None
    words = page.get_text("words")
    for first, second, third in zip(words, words[1:], words[2:]):
        if first[4] == "Major" and second[4] == "Capital" and third[4].startswith("Expenditure"):
            middle = rect.x0 + rect.width / 2
            return (rect.x0, middle) if first[0] < middle else (middle, rect.x1)
    return None


def from_annual_report(path):
    """Capex by year (NT$ billions) and the capacity added, from an annual report."""
    records, added = [], []
    name = os.path.basename(path)
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = " ".join(page.get_text().split())
            if "Capital Expenditure" not in text and "capacity increased" not in text:
                continue                         # most pages have neither; skip them quickly
            lines = page_lines(page, x_range=heading_half(page))
            for match in CAPACITY.finditer(" ".join(lines)):
                added.append({"period": match.group(2), "capacity_added_m": float(match.group(1)),
                              "source": f"{name} p{page_no}"})
            for i, line in enumerate(lines):
                if "Major Capital Expenditure" not in line:
                    continue
                below = lines[i + 1:i + 30]
                if not any("NT$ thousands" in b for b in below):
                    continue
                by_year, complete = read_capex_table(below)
                for year, value in by_year.items():
                    records.append({"period": year, "currency": "NT", "value": value / 1e6,
                                    "complete": complete, "source": f"{name} p{page_no}"})
                if by_year:
                    break                        # the heading often appears twice; read the table once
    return records, added


def is_pdf(path):
    """A real PDF starts with '%PDF'. A failed download is often a small web page saved under a .pdf name."""
    with open(path, "rb") as f:
        return f.read(4) == b"%PDF"


def collect(raw_dir):
    """Read every management report and annual report in raw_dir."""
    records, added, unreadable, not_pdf = [], [], [], []
    for path in sorted(glob.glob(os.path.join(raw_dir, "tsmc_*_management_report.pdf"))):
        if not is_pdf(path):
            not_pdf.append(os.path.basename(path))
            continue
        found = from_management_report(path)
        records += found
        if not found:
            unreadable.append(os.path.basename(path))
    for path in sorted(glob.glob(os.path.join(raw_dir, "tsmc_*_annual_report.pdf"))):
        if not is_pdf(path):
            not_pdf.append(os.path.basename(path))
            continue
        found, capacity = from_annual_report(path)
        records += found
        added += capacity
        if not found:
            unreadable.append(os.path.basename(path))
    return pd.DataFrame(records), pd.DataFrame(added), unreadable, not_pdf


def disagreements(records):
    """Periods reported in several places with numbers that differ by more than rounding."""
    spread = records.groupby(["period", "currency", "complete"])["value"].agg(["min", "max", "count"])
    spread["diff"] = spread["max"] - spread["min"]
    return spread[spread["diff"] > 0.011]


def build_tables(records, added):
    """One row per quarter and one row per year; NT$ and US$ side by side, with where each came from."""
    # A year can come from a full table and from a partial one (no 'Others' row): keep the full one.
    has_full = records.groupby(["period", "currency"])["complete"].transform("any")
    records = records[records["complete"] | ~has_full]
    values = records.groupby(["period", "currency"])["value"].mean().round(2).unstack("currency")
    values = values.rename(columns={"NT": "capex_ntd_bn", "US": "capex_usd_bn"})
    sources = records.groupby("period")["source"].agg(lambda s: "; ".join(sorted(set(s))))
    table = values.join(sources.rename("sources"))
    complete = records.groupby("period")["complete"].all()
    table["note"] = complete.map({True: "", False: "production + R&D only (no Others row)"})

    is_quarter = table.index.str.contains("Q")
    quarterly = table[is_quarter].copy()
    annual = table[~is_quarter].copy()
    annual.index = annual.index.astype(int)
    if len(added):
        capacity = added.groupby("period")["capacity_added_m"].first()
        capacity.index = capacity.index.astype(int)
        annual = annual.join(capacity, how="outer")
    quarterly.index.name, annual.index.name = "quarter", "year"
    order = ["capex_ntd_bn", "capex_usd_bn", "capacity_added_m", "note", "sources"]
    return (quarterly.sort_index()[[c for c in order if c in quarterly]],
            annual.sort_index()[[c for c in order if c in annual]])


def check_year_sums(quarterly, annual):
    """For years with all four quarters in NT$, the quarters should add up to the annual number."""
    nt = quarterly["capex_ntd_bn"].dropna()
    year = nt.index.str[:4].astype(int)
    rows = []
    for y, group in nt.groupby(year):
        if len(group) == 4 and y in annual.index and pd.notna(annual.at[y, "capex_ntd_bn"]):
            rows.append({"year": y, "sum_of_quarters": round(group.sum(), 2),
                         "annual": annual.at[y, "capex_ntd_bn"],
                         "diff": round(group.sum() - annual.at[y, "capex_ntd_bn"], 2)})
    return pd.DataFrame(rows)


def reports_to_download(missing):
    """Each annual report covers its own year and the year before, so pick the fewest reports."""
    todo, picks = sorted(missing, reverse=True), []
    while todo:
        year = todo[0]
        picks.append(year)
        todo = [y for y in todo if y not in (year, year - 1)]
    return sorted(picks)


def main():
    records, added, unreadable, not_pdf = collect(RAW_DIR)
    files = records["source"].str.split(" p").str[0].nunique()
    print(f"讀到 {files} 份報告、{len(records)} 個資本支出數字")
    if not_pdf:
        print("  這些檔案不是 PDF，可能是下載失敗存成了網頁，要重新下載：", "、".join(not_pdf))
    if unreadable:
        print("  這些檔案找不到資本支出表，格式可能不一樣：", "、".join(unreadable))

    bad = disagreements(records)
    print("同一期出現在好幾份報告：", "數字都對得上" if bad.empty else "有對不上的，看下面")
    if not bad.empty:
        print(bad.to_string())

    quarterly, annual = build_tables(records, added)
    print("\n每季資本支出（十億台幣、十億美元）")
    print(quarterly.drop(columns=["sources", "note"]).to_string())
    print("\n每年資本支出（十億台幣、十億美元）；capacity_added_m = 年報說當年增加的產能（百萬片，約當 12 吋）")
    print(annual.drop(columns=["sources", "note"]).to_string())
    partial = [str(y) for y in annual.index[annual["note"].fillna("") != ""]]
    if partial:
        print(f"  {partial[0]}–{partial[-1]} 年：那幾年的年報只列生產設備和研發設備，沒有「其他」那一列，"
              "數字會略少一點（2008–2011 年「其他」約占 0.5%–1.2%）")

    sums = check_year_sums(quarterly, annual)
    if len(sums):
        print("\n四季加總對全年數字（十億台幣）")
        print(sums.to_string(index=False))

    have = set(annual["capex_ntd_bn"].dropna().index)
    last = max(have)
    missing = [y for y in range(FIRST_YEAR, last + 1) if y not in have]
    print(f"\n{FIRST_YEAR} 到 {last} 年的全年資本支出還缺：", "、".join(map(str, missing)) or "沒有缺")
    if missing:
        picks = reports_to_download(missing)
        print(f"  每份年報有當年和前一年，補齊要下載這 {len(picks)} 年的年報：", "、".join(map(str, picks)))
        print("  放進 data/raw/tsmc/，檔名照 tsmc_YYYY_annual_report.pdf，再跑一次這個程式")

    os.makedirs(os.path.dirname(QUARTERLY_PATH), exist_ok=True)
    quarterly.to_csv(QUARTERLY_PATH)
    annual.to_csv(ANNUAL_PATH)
    print(f"\nSaved: {QUARTERLY_PATH}")
    print(f"Saved: {ANNUAL_PATH}")


if __name__ == "__main__":
    main()
