"""Step 7 check: do the top 5 chunks actually help answer the question?

Run from the project folder:
    python src/check_queries.py        search 10 questions, ask you about each chunk, then score
    python src/check_queries.py new    start over (the old file is kept under another name)

Each question is searched two ways: over all chunks, and over management's
chunks only (no analysts' questions, no investor relations staff). A chunk that
shows up both ways is asked about once. For each chunk you type 1 if the chunk
itself helps answer the question, 0 if not. Answers are saved after every
chunk, so you can stop with Ctrl+C and run the same command later to go on.
When every chunk has an answer, the scores for both ways are printed.

The file is saved in data/index, which is not uploaded to GitHub, because it
holds transcript text.
"""
import csv
import sys
import textwrap
import time

import retriever

K = 5
CHECK_FILE = retriever.INDEX_DIR / "retrieval_check.csv"

QUESTIONS = [
    "What does management expect for AI demand next year?",
    "How much capital expenditure does TSMC plan for this year?",
    "When will 2-nanometer (N2) production ramp up?",
    "How is smartphone demand expected to change?",
    "What is driving demand for ASML's EUV systems?",
    "Are customers holding too much inventory?",
    "What is the gross margin outlook and what affects it?",
    "Is there enough advanced packaging (CoWoS) capacity to meet demand?",
    "How do tariffs and overseas fabs affect costs?",
    "How big is MediaTek's data center ASIC opportunity?",
]

MODES = [("全部_排名", "全部段落", False), ("管理層_排名", "只看管理層", True)]
COLUMNS = ["題號", "問題", "全部_排名", "管理層_排名", "分數", "公司", "季度", "講者",
           "身分", "頁碼", "內容", "分析師問題的回答", "相關"]


def one_line(text):
    """Join a chunk's lines into one line."""
    return " ".join(text.split())


def run_searches():
    """Search every question both ways and keep one row per chunk found."""
    vectors, chunks = retriever.get_index()
    rows = []
    for number, question in enumerate(QUESTIONS, 1):
        found = {}   # chunk_id -> row, so a chunk found both ways is one row
        for column, _, only_management in MODES:
            hits = retriever.search(question, k=K, management_only=only_management,
                                    vectors=vectors, chunks=chunks)
            for rank, hit in enumerate(hits, 1):
                key = hit["chunk_id"]
                if key not in found:
                    answer = hit.get("answer")
                    found[key] = {
                        "題號": number,
                        "問題": question,
                        "全部_排名": "",
                        "管理層_排名": "",
                        "分數": round(hit["score"], 3),
                        "公司": retriever.COMPANY_NAMES.get(hit["company"], hit["company"]),
                        "季度": hit["period"],
                        "講者": hit["speaker"].split(" - ")[0],
                        "身分": retriever.ROLE_NAMES[retriever.role(hit)],
                        "頁碼": hit["page_start"],
                        "內容": one_line(hit["text"]),
                        "分析師問題的回答": one_line(answer["text"]) if answer else "",
                        "相關": "",
                    }
                found[key][column] = rank
        rows.extend(found.values())
    save(rows)
    print("10 個問題都搜好了，共", len(rows), "段要看，存在", CHECK_FILE)
    return load_rows()   # read back, so every value is text, the same as when you go on later


def save(rows):
    """Write all rows to the check file (utf-8-sig so Excel shows the Chinese)."""
    with open(CHECK_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load_rows():
    """Read the check file back."""
    with open(CHECK_FILE, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ask(rows):
    """Ask about every chunk that has no answer yet, saving after each one."""
    todo = [r for r in rows if r["相關"] not in ("0", "1")]
    for count, row in enumerate(todo):
        print()
        print("=" * 70)
        print("第", row["題號"], "題：", row["問題"], "　（還剩", len(todo) - count, "段）")
        print(row["公司"], row["季度"], "|", row["身分"], "|", row["講者"], "| 第", row["頁碼"], "頁")
        print(textwrap.fill(row["內容"], 100))
        if row["分析師問題的回答"]:
            print("↳ 後面接著的回答（只是參考，不算在這段裡）：")
            print(textwrap.fill(row["分析師問題的回答"][:600], 100))
        while True:
            try:
                answer = input("這段本身能幫忙回答這題嗎？能打 1，不能打 0：").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                print("先停在這裡，答過的都存好了。下次打同一個指令會接著問。")
                return False
            if answer in ("0", "1"):
                break
        row["相關"] = answer
        save(rows)
    return True


def score(rows):
    """Print Precision@5, hit rate and MRR for both ways of searching."""
    print()
    print("分數（10 題，每題看前", K, "名）")
    for column, name, _ in MODES:
        precision, hit, reciprocal = 0.0, 0, 0.0
        for number in range(1, len(QUESTIONS) + 1):
            ranks = sorted(int(r[column]) for r in rows
                           if r["題號"] == str(number) and r[column] and r["相關"] == "1")
            precision += len(ranks) / K
            if ranks:
                hit += 1
                reciprocal += 1 / ranks[0]
        n = len(QUESTIONS)
        print(name + "：Precision@5", str(round(100 * precision / n)) + "%",
              "｜命中率", str(round(100 * hit / n)) + "%",
              "｜MRR", round(reciprocal / n, 2))
    analysts = sum(1 for r in rows if r["全部_排名"] and r["身分"] == "分析師")
    print("「全部段落」的前", K, "名裡，分析師的提問一共", analysts, "段")
    print()
    print("Precision@5：前 5 名裡平均有幾成相關")
    print("命中率：前 5 名裡至少有 1 段相關的題目，佔幾成")
    print("MRR：第一段相關的排第幾，取倒數再平均（第 1 名算 1、第 2 名算 0.5，越接近 1 越好）")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "new" and CHECK_FILE.exists():
        old = CHECK_FILE.with_name("retrieval_check_" + time.strftime("%Y%m%d_%H%M") + ".csv")
        CHECK_FILE.rename(old)
        print("舊的檔案改名成", old.name, "，重新開始")
    if CHECK_FILE.exists():
        rows = load_rows()
    else:
        rows = run_searches()
    if ask(rows):
        score(rows)
