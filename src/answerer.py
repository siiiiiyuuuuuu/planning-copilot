"""Step 7: answer a question from the transcripts with a local LLM, citing pages.

What happens for one question:
  1. Search management's chunks only (no analysts, no investor relations staff)
     and keep the top 5. On the 12/29 10-question check, this way found more
     useful chunks than searching everything (Precision@5 68% vs 46%).
  2. Put the chunks newest call first, number them [1] to [5] and send them with
     the question to the LLM. The instructions include today's date, so "next
     year" means a real year, and each chunk shows the year its call was held,
     so "this year" inside a chunk means a real year too. A chunk that starts in
     the middle of a sentence gets the words just before it, and an answer in
     the Q&A gets the question it answers, both marked as help for reading.
     The LLM replies in JSON: whether the chunks hold enough to answer
     (answerable), why (reason), which numbers it used (evidence), and the
     answer with [n] after each sentence.
  3. The program turns the numbers back into chunk IDs and writes the sources
     from the chunk data (company, quarter, speaker, page). The LLM never
     writes a page number itself, so it cannot make one up.
  4. If the chunks are not enough, a keyword search (BM25) adds up to 5 more
     chunks and the LLM is asked once more. If that is still not enough, the
     program prints one fixed sentence instead of a guess, and shows the chunks.
  5. The program checks the answer and prints warnings to check by hand:
     sentences without a source number, and a company named in the answer
     with no cited chunk from that company.
  6. Each question adds one line to data/index/qa_log.jsonl: the search mode,
     whether the keyword search ran, the chunk IDs, the LLM's verdict and the
     warnings.

Changes after the 12/31 check of 10 questions (eval/manual_check_20261231.md):
newest-first order, the year each call was held, the words before a chunk,
the keyword search, the warnings, and no prompt reuse on llama.cpp so the same
question gets the same answer. Not built yet: searching analysts' questions
too when the chunks are not enough.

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
CONTEXT_CHARACTERS = 300   # how much text from before a chunk is shown to help read it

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
# 1/1: the 10-question check found old numbers used instead of newer ones, "this
# year" inside a source read as next year, and sentences without a source number,
# so the sources now come newest first with the year each call was held.
# 1/1, second round: with 10 sources the LLM predicted TSMC's stock price, and a
# question with no year was refused because the sources did not cover "this year
# or next year". So predictions now count as not answerable, the date only applies
# when the question names "this year" or "next year", and plans and targets count
# as a view.
SYSTEM_PROMPT = """You answer questions about semiconductor companies' earnings calls.
Use only the numbered sources below the question. Do not use outside knowledge, and
never add a prediction or conclusion of your own.
Today is <TODAY>. Only if the question says "this year" or "next year", read them as
<THIS_YEAR> and <NEXT_YEAR>. If the question names no period, answer with the newest
view in the sources and say which period it covers.

About the sources:
- They are listed from the newest call to the oldest. Each one shows the company,
  the quarter, and the year the call was held (a fourth-quarter call is held early
  in the next year).
- Inside a source, "this year" means the year that call was held and "next year"
  the year after it. Write the actual year in your answer, and keep every number
  with the year it belongs to.
- Text in brackets before a source, such as the question an analyst asked or the
  words just before the passage, is only there to help you read the source.

Reply in JSON with these fields:
- reason: one sentence on whether the sources answer the question, and which ones do.
- answerable: true if the sources give management's view on what the question asks
  (an outlook, a plan, a target or guidance), even without an exact number, or for a
  longer period that includes the one asked (for example "the next few years").
  Use false if the sources only mention the topic without a view on it, if they are
  about something else (for example a company's own figures when the question asks
  about its customers), or if answering would need your own prediction (for example
  a stock price).
- evidence: the numbers of the sources your answer uses, for example [1, 3].
  Use [] when answerable is false.
- answer: 2 to 5 sentences in English. End every sentence with the number of the
  source it comes from, in square brackets, for example [2]. If the sources give
  no exact number, or do not speak about exactly the period asked, say so. If
  sources give different numbers or plans for the same thing, give the newest one,
  name its quarter, and say that it replaced the earlier one.
  Use "" when answerable is false."""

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


def call_year(period):
    """The year a call was held: a fourth-quarter call is held early the next year.

    "2025Q4" -> 2026 (TSMC's 4Q25 call was in January 2026), "2026Q2" -> 2026.
    """
    year = int(period[:4])
    if period.endswith("Q4"):
        return year + 1
    return year


def prompt_label(chunk):
    """The source line the LLM sees: where the chunk came from and the year of the call."""
    company = retriever.COMPANY_NAMES.get(chunk["company"], chunk["company"])
    doc = DOC_NAMES.get(chunk["doc_type"], chunk["doc_type"])
    label = source_label(chunk)
    first = company + " " + chunk["period"] + " " + doc
    return label.replace(first, first + " (held in " + str(call_year(chunk["period"])) + ")", 1)


def newest_first(hits):
    """Newest call first; chunks from the same quarter keep their search order.

    With the best-scoring chunk first, the LLM often took an older quarter's
    number (2026 capex of USD52-56B from January, not USD60-64B from July).
    """
    return sorted(hits, key=lambda hit: hit["period"], reverse=True)


_positions = {}


def position(chunk_id, chunks):
    """Where a chunk sits in the index, so the chunk before it can be found."""
    if len(_positions) != len(chunks):
        _positions.clear()
        for i, c in enumerate(chunks):
            _positions[c["chunk_id"]] = i
    return _positions.get(chunk_id)


def tail(text, characters):
    """The last part of a text, starting at a whole word."""
    text = " ".join(text.split())
    if len(text) <= characters:
        return text
    part = text[-characters:]
    return "..." + part[part.find(" ") + 1:]


def starts_mid_sentence(text):
    """True for a chunk such as "half of this year, and we expect ..." (cut from a long turn)."""
    text = text.lstrip()
    return bool(text) and (text[0].islower() or text[0] in ",;:)")


def context_before(hit, chunks):
    """Text from just before a chunk that helps the LLM read it, or "".

    chunker.py cuts a long turn into pieces of about 1,500 characters, so a piece
    can start in the middle of a sentence. On 12/31 one began "half of this year,
    and we expect between 2% and 3% dilution": the subject, the 2-nanometer ramp,
    was in the piece before, and the LLM took the 2-3% for overseas fabs. Such a
    piece gets the end of the piece before it. An answer in the Q&A gets the
    question it answers (the analyst's, or investor relations' summary of it).
    """
    i = position(hit["chunk_id"], chunks)
    if not i:
        return ""
    before = chunks[i - 1]
    if before["source_file"] != hit["source_file"]:
        return ""
    if before["speaker"] == hit["speaker"]:
        if starts_mid_sentence(hit["text"]):
            return "words just before this passage: " + tail(before["text"], CONTEXT_CHARACTERS)
        return ""
    if hit["section"] == "qa" and retriever.role(hit) == "management":
        for j in range(i - 1, max(i - 5, -1), -1):
            c = chunks[j]
            if c["source_file"] != hit["source_file"] or c["section"] != "qa":
                break
            if retriever.role(c) in ("analyst", "ir"):
                return "question this passage answers: " + tail(c["text"], CONTEXT_CHARACTERS)
    return ""


def build_prompt(question, hits, chunks):
    """The question, then each chunk with its number, where it came from, and help for reading it."""
    lines = ["Question: " + question, "", "Sources (newest call first):"]
    number = 1
    for hit in hits:
        lines.append("[" + str(number) + "] " + prompt_label(hit))
        help_text = context_before(hit, chunks)
        if help_text:
            lines.append("(" + help_text + ")")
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


def ask_llm(question, hits, chunks):
    """Send the question and chunks to the LLM server. Return its reply text and model name."""
    body = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": build_prompt(question, hits, chunks)},
        ],
        "temperature": 0,     # same question, same answer: easier to check
        "max_tokens": 800,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "answer", "schema": REPLY_SCHEMA}},
    }
    if "127.0.0.1" in LLM_URL or "localhost" in LLM_URL:
        # llama.cpp reuses work from the previous question by default. On 12/31 the
        # same question then got a differently worded answer on a second run, so
        # each question is read from scratch. Hosted APIs do not know this setting.
        body["cache_prompt"] = False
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


def ask_once(question, hits, chunks):
    """Ask the LLM about these chunks and check its reply.

    Returns a dict: answerable (True, False, or None when no usable reply came
    back), reason, answer, used (source numbers), problem, raw_reply, model, seconds.
    """
    result = {"answerable": None, "reason": "", "answer": "", "used": [],
              "problem": None, "raw_reply": "", "model": LLM_MODEL, "seconds": None}
    started = time.time()
    waited = "等了 " + str(TIMEOUT_SECONDS) + " 秒還沒有回答"
    try:
        result["raw_reply"], result["model"] = ask_llm(question, hits, chunks)
    except urllib.error.HTTPError as error:       # the server answered with an error
        text = error.read().decode("utf-8", "replace")
        result["problem"] = "伺服器回錯誤 " + str(error.code) + "：" + text[:300]
    except urllib.error.URLError as error:        # no server, or no answer in time
        if isinstance(error.reason, TimeoutError):
            result["problem"] = waited
        else:
            result["problem"] = "連不到 LLM 伺服器（" + LLM_URL + "）"
    except TimeoutError:
        result["problem"] = waited
    except ConnectionError:
        result["problem"] = "和 LLM 伺服器的連線中斷"
    except ValueError as error:
        result["problem"] = str(error)
    result["seconds"] = round(time.time() - started, 1)

    if result["problem"] is None:
        verdict = read_reply(result["raw_reply"], len(hits))
        if verdict is None:
            result["problem"] = "LLM 的回答不是 JSON"
        else:
            for key in ("answerable", "reason", "answer", "used", "problem"):
                result[key] = verdict[key]
    return result


# "C.C. Wei", "U.S." and "Dr." end with a period but do not end a sentence.
ABBREVIATIONS = re.compile(r"\b(?:[A-Z]\.){1,3}|\b(?:Dr|Mr|Ms|vs|Inc|Ltd|Co)\.")


def sentences(text):
    """Split an answer into sentences, without cutting "C.C. Wei" in two."""
    protected = ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", "\u2024"), text)
    parts = re.split(r"(?<=[.!?])\s+", protected)
    return [part.replace("\u2024", ".").strip() for part in parts if part.strip()]


def check_answer(answer, hits, used):
    """Warnings for a reader to check by hand; the answer itself is not changed.

    - sentences with no source number: it is not clear where they come from
    - a company named in the answer with no cited chunk from that company: on
      12/31 an answer gave MediaTek's view but cited only TSMC chunks
    """
    warnings = []
    missing = [s for s in sentences(answer) if not NUMBERS_IN_BRACKETS.search(s)]
    if missing:
        warnings.append(str(len(missing)) + " 句沒有標出處，例如：「" + missing[0][:60] + "」")
    cited = set()
    for n in used:
        cited.add(hits[n - 1]["company"])
    for key, name in retriever.COMPANY_NAMES.items():
        if re.search(r"\b" + name + r"\b", answer) and key not in cited:
            warnings.append("答案提到 " + name + "，但沒有引用 " + name + " 的段落")
    return warnings


def answer_question(question, vectors=None, chunks=None):
    """Search, ask the LLM, search again by keyword if needed, check and log.

    Returns the log line (a dict) and the chunks that were sent to the LLM.
    answerable is True, False, or None when no usable reply came back.
    """
    if vectors is None:
        vectors, chunks = retriever.get_index()
    hits = newest_first(retriever.search(question, k=K, management_only=True,
                                         vectors=vectors, chunks=chunks))
    result = ask_once(question, hits, chunks)
    seconds = result["seconds"]
    first_try = None

    if result["answerable"] is False:
        # Not enough in the 5 chunks: add chunks that share exact words with the
        # question (a year, a name) and ask once more.
        seen = set(hit["chunk_id"] for hit in hits)
        added = []
        for hit in retriever.keyword_search(question, chunks, k=K, management_only=True):
            if hit["chunk_id"] not in seen:
                hit["found_by"] = "keyword"
                added.append(hit)
        if added:
            first_try = {"retrieved_chunk_ids": [hit["chunk_id"] for hit in hits],
                         "reason": result["reason"], "problem": result["problem"]}
            hits = newest_first(hits + added)
            result = ask_once(question, hits, chunks)
            seconds = round(seconds + result["seconds"], 1)

    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "search_mode": SEARCH_MODE + ("+keyword" if first_try else ""),
        "k": K,
        "order": "newest_first",
        "fallback_triggered": first_try is not None,
        "first_try": first_try,
        "retrieved_chunk_ids": [hit["chunk_id"] for hit in hits],
        "retrieved_scores": [round(hit["score"], 3) for hit in hits],
        "found_by_keyword": [hit["chunk_id"] for hit in hits if hit.get("found_by") == "keyword"],
        "model": result["model"],
        "llm_seconds": seconds,
        "answerable": result["answerable"],
        "reason": result["reason"],
        "evidence_chunk_ids": [hits[n - 1]["chunk_id"] for n in result["used"]],
        "answer": result["answer"],
        "warnings": [],
        "problem": result["problem"],
    }
    if result["answerable"]:
        record["warnings"] = check_answer(result["answer"], hits, result["used"])
    if result["problem"] is not None and result["raw_reply"]:
        record["raw_reply"] = result["raw_reply"][:2000]   # kept to see what went wrong

    save_log(record)
    return record, hits


def show(record, hits):
    """Print the answer and its sources, or the fixed sentence and the chunks that were read."""
    print("問題：", record["question"])
    print("搜尋方式：只看管理層，取前", K, "段，照季度從新到舊排；不夠時再用關鍵字找")
    if record["fallback_triggered"]:
        print("（前 " + str(K) + " 段不夠回答，用關鍵字多找了 " + str(len(record["found_by_keyword"]))
              + " 段，再問一次）")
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
            print("等它顯示 listening on http://127.0.0.1:8080 再跑一次。")
    elif record["answerable"]:
        print("Answer:")
        print(textwrap.fill(record["answer"], 100, break_on_hyphens=False))
        print()
        print("Sources:")
        for n in used:
            print("[" + str(n) + "]", source_label(hits[n - 1]))
        for warning in record["warnings"]:
            print("⚠ 請自己確認：" + warning)
    else:
        print("Answer:")
        print(NOT_ENOUGH)
        if record["problem"] is not None:
            print("（LLM " + record["problem"] + "，所以不採用它的回答）")

    print()
    print("送給 LLM 的", len(hits), "段（* 是答案有用到的；關鍵字找到的分數是另一種算法）：")
    number = 1
    for hit in hits:
        mark = "*" if number in used else " "
        how = "關鍵字" if hit.get("found_by") == "keyword" else "分數"
        print(mark, "[" + str(number) + "]", how, round(hit["score"], 3), "|", source_label(hit))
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
