"""Collect TSMC's management guidance from its earnings calls (planning AI, step 6).

At every earnings call TSMC guides the next quarter and the CFO comments on this year's capital
budget. This script reads both from the files in data/raw/tsmc/, one row per earnings call:
- tsmc_YYYYQn_presentation.pdf: the "Guidance" slide gives next quarter's revenue (US$ billions),
  gross margin and operating margin (%), and the exchange rate the margins assume (NT$ per US$).
  The NEXT quarter's presentation repeats that guidance in the "Guidance" column of its income
  statement slide, so the two are checked against each other.
- tsmc_YYYYQn_transcript.pdf: the call date, and the CFO's sentence with this year's capital
  budget range (US$ billions).

Output: data/processed/tsmc_guidance.csv

Run:  python src/guidance.py
"""
import glob
import os
import re
from datetime import datetime

import pandas as pd
import pymupdf

from capex import is_pdf, page_lines, to_label

RAW_DIR = "data/raw/tsmc"
OUT_PATH = "data/processed/tsmc_guidance.csv"

# The Guidance slide, e.g. "Revenue to be between US$34.6 billion and US$35.8 billion"
TITLE = re.compile(r"\b([1-4]Q\d{2}) Guidance\b")                          # "1Q26 Guidance"
REVENUE = re.compile(r"Revenue to be between US\$\s?([\d.]+) billion and US\$\s?([\d.]+) billion")
FX = re.compile(r"exchange rate assumption of 1 US dollar to ([\d.]+) NT dollars")
GROSS = re.compile(r"Gross profit margin to be between ([\d.]+)% and ([\d.]+)%")
OPERATING = re.compile(r"Operating profit margin to be between ([\d.]+)% and ([\d.]+)%")

# The transcript, e.g. "In 2026, we expect our capital budget to be between USD52 billion and USD56 billion"
CAPEX = re.compile(r"capital budget[^.]*?between (?:US\$|USD)\s?([\d.]+) billion and "
                   r"(?:US\$|USD)\s?([\d.]+) billion")
YEAR = re.compile(r"\b(20\d{2})\b")
EVENT_DATE = re.compile(r"EVENT DATE/TIME:\s*([A-Z]+ \d{1,2}, \d{4})")

# The income statement slide: rows whose "Guidance" column we read
TABLE_ROWS = {"Net Revenue (US$ billions)": "revenue", "Gross Margin": "gross_margin",
              "Operating Margin": "operating_margin", "Average Exchange Rate--USD/NTD": "fx"}
RANGE = re.compile(r"([\d.]+)%?-([\d.]+)%?")                                # "34.6-35.8", "63.0%-65.0%"
PLAIN_NUMBER = re.compile(r"[\d.]+")                                        # "31.6", not "+1.9%"

COLUMNS = ["call_quarter", "call_date", "target_quarter",
           "revenue_low_usd_bn", "revenue_high_usd_bn", "revenue_mid_usd_bn",
           "fx_ntd_per_usd", "revenue_mid_ntd_bn",
           "gross_margin_low_pct", "gross_margin_high_pct", "gross_margin_mid_pct",
           "operating_margin_low_pct", "operating_margin_high_pct",
           "capex_year", "capex_low_usd_bn", "capex_high_usd_bn", "capex_note",
           "source_guidance", "source_capex"]

# How the capex notes read in Chinese (the CSV keeps them in English like the other tables)
NOTE_ZH = {"first range in these files": "這幾份檔案裡第一次給", "same range": "範圍不變",
           "raised": "上調", "lowered": "下調", "changed": "範圍改了",
           "towards the high end": "偏範圍的高端", "towards the low end": "偏範圍的低端"}

pymupdf.TOOLS.mupdf_display_errors(False)   # these PDFs trigger harmless repair warnings


def page_texts(path):
    """Each page's text with all spaces and line breaks squeezed to one space: [(page number, text)]."""
    with pymupdf.open(path) as doc:
        return [(number, " ".join(page.get_text().split())) for number, page in enumerate(doc, start=1)]


def call_quarter(path):
    """'data/raw/tsmc/tsmc_2025Q4_presentation.pdf' -> '2025Q4' (the quarter the call reports on)."""
    return os.path.basename(path).split("_")[1]


def next_quarter(quarter):
    """'2025Q4' -> '2026Q1'."""
    year, q = int(quarter[:4]), int(quarter[-1])
    return f"{year + 1}Q1" if q == 4 else f"{year}Q{q + 1}"


def low_high(match):
    """A regex match with two numbers -> (low, high); no match -> (None, None)."""
    return (float(match.group(1)), float(match.group(2))) if match else (None, None)


def from_guidance_slide(path):
    """Next quarter's guidance from the presentation's Guidance slide; {} if there is no such slide."""
    for page_no, text in page_texts(path):
        if not REVENUE.search(text):
            continue
        title, fx = TITLE.search(text), FX.search(text)
        revenue = low_high(REVENUE.search(text))
        gross = low_high(GROSS.search(text))
        operating = low_high(OPERATING.search(text))
        return {"target_quarter": to_label(title.group(1)) if title else None,
                "revenue_low_usd_bn": revenue[0], "revenue_high_usd_bn": revenue[1],
                "fx_ntd_per_usd": float(fx.group(1)) if fx else None,
                "gross_margin_low_pct": gross[0], "gross_margin_high_pct": gross[1],
                "operating_margin_low_pct": operating[0], "operating_margin_high_pct": operating[1],
                "source_guidance": f"{os.path.basename(path)} p{page_no}"}
    return {}


def from_income_table(path):
    """The 'Guidance' column of the income statement slide.

    That column is the guidance given one call earlier for the quarter this presentation reports on.
    Returns ({"revenue": (low, high), "gross_margin": (low, high), "operating_margin": (low, high),
    "fx": value}, "file pN"), or ({}, None) if the slide is not found.
    """
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            if "Statements of Comprehensive Income" not in page.get_text():
                continue
            found = {}
            for line in page_lines(page):
                for label, key in TABLE_ROWS.items():
                    if not line.startswith(label):
                        continue
                    tokens = line[len(label):].split()
                    if key == "fx":            # columns: this quarter, guidance, last quarter, a year ago
                        numbers = [float(t) for t in tokens if PLAIN_NUMBER.fullmatch(t)]
                        if len(numbers) >= 2:
                            found[key] = numbers[1]
                    else:                      # the guidance is the only cell written as a range
                        ranges = [RANGE.fullmatch(t) for t in tokens if RANGE.fullmatch(t)]
                        if ranges:
                            found[key] = low_high(ranges[0])
            if found:
                return found, f"{os.path.basename(path)} p{page_no}"
    return {}, None


def from_transcript(path):
    """The call date and this year's capital budget range from the earnings-call transcript.

    The first sentence with 'capital budget ... between US$a billion and US$b billion' is used:
    it is in the CFO's prepared remarks, before the Q&A where analysts repeat the numbers.
    """
    result = {}
    pages = page_texts(path)
    date = EVENT_DATE.search(pages[0][1]) if pages else None
    if date:   # "JANUARY 15, 2026" -> "2026-01-15"
        result["call_date"] = datetime.strptime(date.group(1).title(), "%B %d, %Y").date().isoformat()
    for page_no, text in pages:
        for sentence in re.split(r"(?<=[.?!])\s+", text):
            capex = CAPEX.search(sentence)
            if not capex:
                continue
            year = YEAR.search(sentence)
            comment = ("towards the high end" if "high end" in sentence else
                       "towards the low end" if "low end" in sentence else "")
            result.update({"capex_year": int(year.group(1)) if year else None,
                           "capex_low_usd_bn": float(capex.group(1)),
                           "capex_high_usd_bn": float(capex.group(2)),
                           "capex_comment": comment, "capex_sentence": sentence,
                           "source_capex": f"{os.path.basename(path)} p{page_no}"})
            return result
    return result


def capex_notes(table):
    """Compare each call's capex range with the call before it (same year): raised, lowered or same."""
    notes, previous = [], {}
    for _, row in table.iterrows():
        if pd.isna(row["capex_low_usd_bn"]):
            notes.append("")
            continue
        now = (row["capex_low_usd_bn"], row["capex_high_usd_bn"])
        before = previous.get(row["capex_year"])
        if before is None:
            note = "first range in these files"
        elif now == before:
            note = "same range"
        elif now[0] >= before[0] and now[1] >= before[1]:
            note = "raised"
        elif now[0] <= before[0] and now[1] <= before[1]:
            note = "lowered"
        else:
            note = "changed"
        if row["capex_comment"]:
            note += "; " + row["capex_comment"]
        previous[row["capex_year"]] = now
        notes.append(note)
    return notes


def collect(raw_dir):
    """One row per earnings call, plus each presentation's Guidance column for the cross-check."""
    rows, columns, not_pdf = [], {}, []
    for path in sorted(glob.glob(os.path.join(raw_dir, "tsmc_*Q*_presentation.pdf"))):
        if not is_pdf(path):
            not_pdf.append(os.path.basename(path))
            continue
        quarter = call_quarter(path)
        columns[quarter] = from_income_table(path)
        row = {"call_quarter": quarter, **from_guidance_slide(path)}
        transcript = os.path.join(raw_dir, f"tsmc_{quarter}_transcript.pdf")
        if os.path.exists(transcript) and is_pdf(transcript):
            row.update(from_transcript(transcript))
        rows.append(row)
    table = pd.DataFrame(rows).reindex(columns=COLUMNS + ["capex_comment", "capex_sentence"])
    return table, columns, not_pdf


def add_midpoints(table):
    """Midpoints, and the revenue midpoint in NT$ at the exchange rate the guidance assumes."""
    table["revenue_mid_usd_bn"] = ((table["revenue_low_usd_bn"] + table["revenue_high_usd_bn"]) / 2).round(2)
    table["revenue_mid_ntd_bn"] = (table["revenue_mid_usd_bn"] * table["fx_ntd_per_usd"]).round(2)
    table["gross_margin_mid_pct"] = ((table["gross_margin_low_pct"] + table["gross_margin_high_pct"]) / 2).round(2)
    table["capex_note"] = capex_notes(table)
    return table


def problems(table):
    """Missing numbers, ranges whose low end is not below the high end, quarters or years that do not line up."""
    found = []
    must_have = ["target_quarter", "revenue_low_usd_bn", "fx_ntd_per_usd", "gross_margin_low_pct",
                 "operating_margin_low_pct", "call_date", "capex_low_usd_bn"]
    pairs = [("revenue_low_usd_bn", "revenue_high_usd_bn"), ("gross_margin_low_pct", "gross_margin_high_pct"),
             ("operating_margin_low_pct", "operating_margin_high_pct"), ("capex_low_usd_bn", "capex_high_usd_bn")]
    for _, row in table.iterrows():
        q = row["call_quarter"]
        missing = [c for c in must_have if pd.isna(row[c])]
        if missing:
            found.append(f"{q} 法說會：找不到 {', '.join(missing)}（檔案缺了或格式不一樣）")
        for low, high in pairs:
            if pd.notna(row[low]) and row[low] >= row[high]:
                found.append(f"{q} 法說會：{low} 不小於 {high}")
        if pd.notna(row["target_quarter"]) and row["target_quarter"] != next_quarter(q):
            found.append(f"{q} 法說會：指引的是 {row['target_quarter']}，不是下一季 {next_quarter(q)}")
        if pd.notna(row["capex_year"]) and pd.notna(row["target_quarter"]) \
                and row["capex_year"] != int(row["target_quarter"][:4]):
            found.append(f"{q} 法說會：資本支出講的是 {row['capex_year']} 年，不是指引那一季的年份")
    return found


def cross_check(table, columns):
    """Each Guidance slide against the Guidance column of the next quarter's presentation."""
    lines = []
    for _, row in table.iterrows():
        target = row["target_quarter"]
        found, source = columns.get(target, ({}, None))
        if not found:
            lines.append(f"  {target}：還沒有 {target} 的簡報可以核對（等下一次法說會）")
            continue
        slide = {"revenue": (row["revenue_low_usd_bn"], row["revenue_high_usd_bn"]),
                 "gross_margin": (row["gross_margin_low_pct"], row["gross_margin_high_pct"]),
                 "operating_margin": (row["operating_margin_low_pct"], row["operating_margin_high_pct"]),
                 "fx": row["fx_ntd_per_usd"]}
        differ = [key for key in slide if found.get(key) != slide[key]]
        if differ:
            lines.append(f"  {target}：對不上的有 {', '.join(differ)}（{source}：{found}）")
        else:
            lines.append(f"  {target}：營收、毛利率、營業利益率、匯率四個都對得上（{source}）")
    return lines


def span(low, high, fmt="g"):
    """(63.0, 65.0) -> '63–65'; with fmt='.1f', (39.0, 40.2) -> '39.0–40.2'; missing -> ''."""
    return f"{low:{fmt}}–{high:{fmt}}" if pd.notna(low) and pd.notna(high) else ""


def main():
    table, columns, not_pdf = collect(RAW_DIR)
    if not_pdf:
        print("這些檔案不是 PDF，可能是下載失敗存成了網頁，要重新下載：", "、".join(not_pdf))
    if table.empty:
        print(f"{RAW_DIR} 裡沒有 tsmc_YYYYQn_presentation.pdf，先下載法說會簡報")
        return
    table = add_midpoints(table)
    print(f"讀到 {len(table)} 場法說會（{table['call_quarter'].iloc[0]} 到 {table['call_quarter'].iloc[-1]}），"
          f"指引的是 {table['target_quarter'].iloc[0]} 到 {table['target_quarter'].iloc[-1]}")

    view = pd.DataFrame({
        "target_quarter": table["target_quarter"], "call_date": table["call_date"],
        "revenue_usd_bn": [span(a, b, ".1f") for a, b in zip(table["revenue_low_usd_bn"],
                                                              table["revenue_high_usd_bn"])],
        "mid_usd_bn": table["revenue_mid_usd_bn"], "fx": table["fx_ntd_per_usd"],
        "mid_ntd_bn": table["revenue_mid_ntd_bn"],
        "gross_margin_pct": [span(a, b) for a, b in zip(table["gross_margin_low_pct"], table["gross_margin_high_pct"])],
        "operating_margin_pct": [span(a, b) for a, b in zip(table["operating_margin_low_pct"],
                                                            table["operating_margin_high_pct"])]})
    print("\n下一季的指引：營收（十億美元）、毛利率和營業利益率（%）；fx = 毛利率指引假設的匯率（1 美元兌幾元台幣）")
    print("mid_ntd_bn = 營收中間值 × fx，換成十億台幣，之後和模型預測（台幣）比較用")
    print(view.to_string(index=False))

    capex = pd.DataFrame({
        "call_quarter": table["call_quarter"], "call_date": table["call_date"], "year": table["capex_year"],
        "capex_usd_bn": [span(a, b) for a, b in zip(table["capex_low_usd_bn"], table["capex_high_usd_bn"])],
        "note": ["，".join(NOTE_ZH.get(part, part) for part in note.split("; ")) if note else ""
                 for note in table["capex_note"]]})
    print("\n全年資本支出的指引（十億美元），note 是跟上一場法說會比")
    print(capex.to_string(index=False))

    print("\n跟下一季簡報損益表的「Guidance」欄核對：")
    print("\n".join(cross_check(table, columns)))

    found = problems(table)
    print("\n檢查缺漏和範圍：", "沒有問題" if not found else "有問題，看下面")
    for line in found:
        print("  " + line)

    print("\n資本支出那句話的原文（抽查用）：")
    for _, row in table.iterrows():
        if pd.notna(row["capex_sentence"]):
            print(f"  {row['call_quarter']} 法說會（{row['source_capex']}）：{row['capex_sentence']}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    table[COLUMNS].to_csv(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
