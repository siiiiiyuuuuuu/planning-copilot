"""Step 7: answer a question from the transcripts with a local LLM, citing pages.

What happens for one question:
  1. Search management's chunks only (no analysts, no investor relations staff)
     and keep the top 5. On the 12/29 10-question check, this way found more
     useful chunks than searching everything (Precision@5 68% vs 46%).
  2. Number the 5 chunks [1] to [5] and send them with the question to the LLM.
     The instructions include today's date, so "next year" means a real year.
     The LLM replies in JSON: whether the chunks hold enough to answer
     (answerable), why (reason), which numbers it used (evidence), and the
     answer with [n] after each fact.
  3. The program turns the numbers back into chunk IDs and writes the sources
     from the chunk data (company, quarter, speaker, page). The LLM never
     writes a page number itself, so it cannot make one up.
  4. If the chunks are not enough, the program prints one fixed sentence
     instead of a guess, and shows the closest chunks.
  5. Each question adds one line to data/index/qa_log.jsonl: the search mode,
     whether a fallback search ran, the chunk IDs, and the LLM's verdict.

Not built yet: when the chunks are not enough, search again over all speakers
(analyst questions come with management's answer), add keyword search (BM25),
merge the results and ask again. Until then fallback_triggered is always false.

The LLM runs on this Mac with llama.cpp. Start it in another Terminal window
and leave that window open:
    llama-server -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M -c 8192 -ngl 99 --port 8080
The first time, it downloads the model file (about 2 GB).

Then, from the project folder:
    python src/answerer.py                    answer the example question
    python src/answerer.py "your question"    answer your own question
"""
import json
import os
import re
import sys
import textwrap
import time
import urllib.error
import urllib.request

import retriever

K = 5
SEARCH_MODE = "management_only"
LOG_FILE = retriever.INDEX_DIR / "qa_log.jsonl"

# Any server that speaks the OpenAI chat API works. These settings only need
# changing for another server, e.g. LLM_URL=http://... python src/answerer.py
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")
LLM_MODEL = os.environ.get("LLM_MODEL", "local")
# Only a hosted API needs a key. It is read from the environment, never written here.
LLM_API_KEY = os.environ.get("LLM_API_KEY")
TIMEOUT_SECONDS = 300

NOT_ENOUGH = ("Based on the documents retrieved so far, "
              "there is not enough information to confirm this.")

DOC_NAMES = {"transcript": "earnings call", "prepared_remarks": "prepared remarks"}

# 12/31: the first version said "true only if the sources contain enough" and
# refused "What does management expect for AI demand next year?" although C.C. Wei
# gave his view on 2027 and on the years to 2030. The LLM also did not know which
# year "next year" is. So it now gets today's date, and a view without an exact
# number, or for a longer period that includes the one asked, counts as an answer.
SYSTEM_PROMPT = """You answer questions about semiconductor companies' earnings calls.
Use only the numbered sources below the question. Do not use outside knowledge.
Today is <TODAY>, so in the question "this year" means <THIS_YEAR> and "next year"
means <NEXT_YEAR>. Each source shows the quarter of the call it comes from.

Reply in JSON with these fields:
- reason: one sentence on whether the sources answer the question, and which ones do.
- answerable: true if the sources give management's view on what the question asks,
  even without an exact number, or for a longer period that includes the one asked
  (for example "the next few years"). Use false if the sources only mention the
  topic without a view on it, or are about something else (for example a company's
  own figures when the question asks about its customers).
- evidence: the numbers of the sources your answer uses, for example [1, 3].
  Use [] when answerable is false.
- answer: 2 to 5 sentences in English. After each fact, put its source number
  in square brackets, for example [2]. If the sources give no exact number, or do
  not speak about exactly the period asked, say so. Use "" when answerable is false.

If sources from different quarters say different things, start with the latest
quarter and say which quarter each point comes from."""

# The server lets the LLM write only JSON with exactly these four fields.
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "answerable": {"type": "boolean"},
        "evidence": {"type": "array", "items": {"type": "integer"}},
        "answer": {"type": "string"},
    },
    "required": ["reason", "answerable", "evidence", "answer"],
    "additionalProperties": False,
}

# [2] or [1, 3] inside the answer
NUMBERS_IN_BRACKETS = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def speaker_name(chunk):
    """The speaker without the company: "C.C. Wei - TSMC Ltd - Chairman" -> "C.C. Wei"."""
    speaker = chunk["speaker"]
    if speaker.startswith("A – ") or speaker.startswith("A - "):   # MediaTek marks answers "A –"
        speaker = speaker[4:]
    return speaker.split(" - ")[0]


def source_label(chunk):
    """Where a chunk came from, e.g. "TSMC 2026Q3 earnings call, C.C. Wei, page 4"."""
    company = retriever.COMPANY_NAMES.get(chunk["company"], chunk["company"])
    doc = DOC_NAMES.get(chunk["doc_type"], chunk["doc_type"])
    if chunk["page_end"] != chunk["page_start"]:
        pages = "pages " + str(chunk["page_start"]) + "-" + str(chunk["page_end"])
    else:
        pages = "page " + str(chunk["page_start"])
    return company + " " + chunk["period"] + " " + doc + ", " + speaker_name(chunk) + ", " + pages


def build_prompt(question, hits):
    """The question, then each chunk with its number and where it came from."""
    lines = ["Question: " + question, "", "Sources:"]
    number = 1
    for hit in hits:
        lines.append("[" + str(number) + "] " + source_label(hit))
        lines.append(" ".join(hit["text"].split()))
        lines.append("")
        number += 1
    return "\n".join(lines)


def system_prompt(today=None):
    """The instructions with today's date filled in, so "next year" has a meaning."""
    if today is None:
        today = time.localtime()
    year = today.tm_year
    return (SYSTEM_PROMPT.replace("<TODAY>", time.strftime("%Y-%m-%d", today))
            .replace("<THIS_YEAR>", str(year))
            .replace("<NEXT_YEAR>", str(year + 1)))


def ask_llm(question, hits):
    """Send the question and chunks to the LLM server. Return its reply text and model name."""
    body = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
        "temperature": 0,     # same question, same answer: easier to check
        "max_tokens": 800,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "answer", "schema": REPLY_SCHEMA}},
    }
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = "Bearer " + LLM_API_KEY
    request = urllib.request.Request(LLM_URL, data=json.dumps(body).encode("utf-8"),
                                     headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        text = response.read().decode("utf-8", "replace")
    try:
        data = json.loads(text)
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError("伺服器的回應格式不對：" + text[:200])
    if choice.get("finish_reason") == "length":
        raise ValueError("回答太長，寫到 max_tokens 被截斷")
    return content, data.get("model", LLM_MODEL)


def numbers_in(text):
    """Every source number written as [2] or [1, 3] in the text."""
    numbers = []
    for group in NUMBERS_IN_BRACKETS.findall(text):
        for piece in group.split(","):
            numbers.append(int(piece))
    return numbers


def drop_bad_numbers(text, count):
    """Remove source numbers that do not exist, e.g. [7] when there are 5 sources."""
    def keep_good(match):
        good = []
        for piece in match.group(1).split(","):
            if 1 <= int(piece) <= count:
                good.append(piece.strip())
        if not good:
            return ""
        return "[" + ", ".join(good) + "]"
    text = " ".join(NUMBERS_IN_BRACKETS.sub(keep_good, text).split())
    return text.replace(" .", ".").replace(" ,", ",")


def read_reply(raw, count):
    """Check the LLM's reply. Return a dict, or None if the reply is not JSON.

    Only source numbers from 1 to count are kept. An answer without a valid
    source number is not accepted, so every printed answer has a citation.
    """
    try:
        reply = json.loads(raw)
    except json.JSONDecodeError:
        # Some servers add words around the JSON: try the part between the outer braces.
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            reply = json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(reply, dict):
        return None

    answer = str(reply.get("answer") or "").strip()
    evidence = reply.get("evidence")
    if not isinstance(evidence, list):
        evidence = []

    used = []
    for n in evidence + numbers_in(answer):
        if isinstance(n, str) and n.strip().isdigit():
            n = int(n)
        if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= count and n not in used:
            used.append(n)
    used.sort()

    answerable = reply.get("answerable") is True
    problem = None
    if answerable and not answer:
        answerable, problem = False, "說可以回答，但回答是空的"
    elif answerable and not used:
        answerable, problem = False, "說可以回答，但沒有附有效的來源編號"
    if not answerable:
        answer, used = "", []

    return {
        "answerable": answerable,
        "reason": str(reply.get("reason") or "").strip(),
        "answer": drop_bad_numbers(answer, count),
        "used": used,
        "problem": problem,
    }


def save_log(record):
    """Add one line to data/index/qa_log.jsonl (that folder is not uploaded to GitHub)."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def answer_question(question, vectors=None, chunks=None):
    """Search, ask the LLM, check its reply and save a log line.

    Returns the log line (a dict) and the chunks that were searched up.
    answerable is True, False, or None when no usable reply came back.
    """
    hits = retriever.search(question, k=K, management_only=True,
                            vectors=vectors, chunks=chunks)
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "search_mode": SEARCH_MODE,
        "k": K,
        "fallback_triggered": False,
        "retrieved_chunk_ids": [hit["chunk_id"] for hit in hits],
        "retrieved_scores": [round(hit["score"], 3) for hit in hits],
        "model": LLM_MODEL,
        "llm_seconds": None,
        "answerable": None,
        "reason": "",
        "evidence_chunk_ids": [],
        "answer": "",
        "problem": None,
    }

    started = time.time()
    raw = ""
    waited = "等了 " + str(TIMEOUT_SECONDS) + " 秒還沒有回答"
    try:
        raw, record["model"] = ask_llm(question, hits)
    except urllib.error.HTTPError as error:       # the server answered with an error
        text = error.read().decode("utf-8", "replace")
        record["problem"] = "伺服器回錯誤 " + str(error.code) + "：" + text[:300]
    except urllib.error.URLError as error:        # no server, or no answer in time
        if isinstance(error.reason, TimeoutError):
            record["problem"] = waited
        else:
            record["problem"] = "連不到 LLM 伺服器（" + LLM_URL + "）"
    except TimeoutError:
        record["problem"] = waited
    except ConnectionError:
        record["problem"] = "和 LLM 伺服器的連線中斷"
    except ValueError as error:
        record["problem"] = str(error)
    record["llm_seconds"] = round(time.time() - started, 1)

    if record["problem"] is None:
        verdict = read_reply(raw, len(hits))
        if verdict is None:
            record["problem"] = "LLM 的回答不是 JSON"
        else:
            record["answerable"] = verdict["answerable"]
            record["reason"] = verdict["reason"]
            record["answer"] = verdict["answer"]
            record["problem"] = verdict["problem"]
            for n in verdict["used"]:
                record["evidence_chunk_ids"].append(hits[n - 1]["chunk_id"])
    if record["problem"] is not None and raw:
        record["raw_reply"] = raw[:2000]   # kept to see what went wrong

    save_log(record)
    return record, hits


def show(record, hits):
    """Print the answer and its sources, or the fixed sentence and the closest chunks."""
    print("問題：", record["question"])
    print("搜尋方式：只看管理層，取前", K, "段（證據不夠時擴大搜尋，還沒做）")
    print()

    used = []
    number = 1
    for hit in hits:
        if hit["chunk_id"] in record["evidence_chunk_ids"]:
            used.append(number)
        number += 1

    if record["answerable"] is None:
        print("沒有得到可用的 LLM 回答：", record["problem"])
        if record["problem"].startswith("連不到"):
            print("先在另一個終端機視窗啟動 LLM 伺服器（指令在 src/answerer.py 最上面），")
            print("等它顯示 server is listening 再跑一次。")
    elif record["answerable"]:
        print("Answer:")
        print(textwrap.fill(record["answer"], 100, break_on_hyphens=False))
        print()
        print("Sources:")
        for n in used:
            print("[" + str(n) + "]", source_label(hits[n - 1]))
    else:
        print("Answer:")
        print(NOT_ENOUGH)
        if record["problem"] is not None:
            print("（LLM " + record["problem"] + "，所以不採用它的回答）")

    print()
    print("取回的", len(hits), "段（* 是答案有用到的）：")
    number = 1
    for hit in hits:
        mark = "*" if number in used else " "
        print(mark, "[" + str(number) + "]", "分數", round(hit["score"], 3), "|", source_label(hit))
        if record["answerable"] is False:
            print("      " + " ".join(hit["text"].split())[:160] + " ...")
        number += 1

    print()
    if record["reason"]:
        print("LLM 的理由：", record["reason"])
    print("LLM 花了", record["llm_seconds"], "秒；這次的紀錄加在", LOG_FILE, "最後一行")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = sys.argv[1]
    else:
        question = "What does management expect for AI demand next year?"
    vectors, chunks = retriever.get_index()
    record, hits = answer_question(question, vectors, chunks)
    show(record, hits)
    if record["answerable"] is None:
        sys.exit(1)
