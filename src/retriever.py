"""Step 7: build a vector index of the transcript chunks, then search it.

Each chunk (one speaker's turn, cut to about 1,500 characters by chunker.py)
becomes a list of 384 numbers, called an embedding, that stands for its meaning.
A question becomes 384 numbers the same way. The chunks whose numbers point in
the most similar direction to the question's are the best matches.

Run from the project folder:
    python src/retriever.py build                rebuild the index and count tokens
    python src/retriever.py                      search one example question (top 5)
    python src/retriever.py "your question"      search your own question (top 5)
    python src/retriever.py "your question" 10   show the top 10 instead

Searching reuses the saved index. It is rebuilt only when it is missing or a
transcript file in data/processed is newer than it. After changing
passage_text() or the model, run "build" yourself.

keyword_search() is a second way to search (BM25): it looks only at the words
themselves. answerer.py uses it when the meaning-based search did not find enough.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

PROCESSED = Path("data/processed")
INDEX_DIR = Path("data/index")
VECTORS_FILE = INDEX_DIR / "embeddings.npy"
CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"

# A small, free English embedding model that runs on a laptop CPU.
# It gives 384 numbers per text and reads at most 512 tokens of each text;
# build_index() counts the tokens to check that no chunk is cut off.
MODEL_NAME = "BAAI/bge-small-en-v1.5"
# This model expects a question, but not a passage, to start with this sentence.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

COMPANY_NAMES = {"tsmc": "TSMC", "mediatek": "MediaTek", "asml": "ASML"}
ROLE_NAMES = {"analyst": "分析師", "ir": "投資人關係", "management": "管理層"}

_model = None


def get_model():
    """Load the embedding model the first time it is needed, then reuse it."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def transcript_files():
    """The chunk files that chunker.py saved in data/processed."""
    files = sorted(PROCESSED.glob("*_transcript.jsonl"))
    files += sorted(PROCESSED.glob("*_prepared_remarks.jsonl"))
    return files


def load_chunks():
    """Read every chunk that chunker.py saved, in file order."""
    chunks = []
    for path in transcript_files():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
    return chunks


def passage_text(chunk):
    """The text that gets turned into numbers: company and quarter, then the words.

    Many chunks never name the company ("we expect demand to stay strong"),
    so the label helps a question such as "What does TSMC expect" find them.
    """
    company = COMPANY_NAMES.get(chunk["company"], chunk["company"])
    return company + " " + chunk["period"] + " earnings call. " + chunk["text"]


def embed(texts, is_query=False):
    """Turn a list of texts into vectors of length 1, one row per text."""
    if is_query:
        texts = [QUERY_PREFIX + t for t in texts]
    vectors = get_model().encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=not is_query,
    )
    return np.asarray(vectors, dtype=np.float32)


def count_tokens(texts):
    """Count each text's tokens with the model's own tokenizer, nothing cut off.

    Returns None if this version of the library does not expose the tokenizer.
    """
    tokenizer = getattr(get_model(), "tokenizer", None)
    if tokenizer is None:
        return None
    try:
        return [len(tokenizer(t)["input_ids"]) for t in texts]
    except Exception:
        return None


def check_tokens(texts, chunks):
    """Print the longest chunk in tokens and how many chunks go past the model's limit."""
    tokens = count_tokens(texts)
    if tokens is None:
        print("這個版本的套件拿不到模型的切字工具，沒有數 token")
        return
    limit = getattr(get_model(), "max_seq_length", None) or 512
    longest = int(np.argmax(tokens))
    c = chunks[longest]
    company = COMPANY_NAMES.get(c["company"], c["company"])
    print("最長一段：", tokens[longest], "個 token（上限", limit, "）｜", company, c["period"],
          "|", c["speaker"].split(" - ")[0], "| 第", c["page_start"], "頁")
    too_long = sum(1 for n in tokens if n > limit)
    print("超過上限、後面會被截掉的段落：", too_long, "段（全部", len(tokens), "段）")


def build_index():
    """Turn every chunk into a vector and save the vectors and chunks in the same order."""
    chunks = load_chunks()
    if not chunks:
        raise SystemExit("找不到逐字稿段落：data/processed 裡沒有 *_transcript.jsonl，要先跑 chunker.py")

    texts = []
    for c in chunks:
        texts.append(passage_text(c))
    vectors = embed(texts)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VECTORS_FILE, vectors)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print("完成：", len(chunks), "段，每段", vectors.shape[1], "個數字，存在", INDEX_DIR)
    check_tokens(texts, chunks)
    return vectors, chunks


def load_index():
    """Read the vectors and chunks that build_index saved."""
    if not VECTORS_FILE.exists():
        raise SystemExit("還沒有索引：先跑一次 python src/retriever.py build")
    vectors = np.load(VECTORS_FILE)
    chunks = []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return vectors, chunks


def index_is_stale():
    """True when there is no index yet, or a transcript file changed after it was built."""
    if not VECTORS_FILE.exists() or not CHUNKS_FILE.exists():
        return True
    built = VECTORS_FILE.stat().st_mtime
    return any(path.stat().st_mtime > built for path in transcript_files())


def get_index():
    """Use the saved index, or build it first if it is missing or out of date."""
    if index_is_stale():
        print("建立向量索引（大約 15 秒）")
        return build_index()
    return load_index()


def role(chunk):
    """Who is talking: "analyst", "ir" (investor relations) or "management".

    TSMC writes analysts as "Name - Firm - Analyst"; MediaTek writes "Q – Name, Firm".
    Investor relations staff mostly repeat the analyst's question or hand over the call.
    """
    speaker = chunk["speaker"]
    if "Analyst" in speaker or speaker.startswith("Q "):
        return "analyst"
    if "Investor Relations" in speaker or " IR " in speaker:
        return "ir"
    return "management"


def answer_after(i, chunks):
    """For an analyst's question at position i, return the management answer that follows.

    Skips the rest of the same question and the investor relations recap.
    Stops at the next analyst's question or at the end of that call's Q&A.
    """
    question = chunks[i]
    for j in range(i + 1, len(chunks)):
        c = chunks[j]
        if c["source_file"] != question["source_file"] or c["section"] != "qa":
            return None
        who = role(c)
        if who == "management":
            return c
        if who == "analyst" and c["speaker"] != question["speaker"]:
            return None
    return None


def search(question, k=5, company=None, management_only=False, vectors=None, chunks=None):
    """Return the k chunks closest in meaning to the question, best first.

    Every vector has length 1, so multiplying two of them (a dot product) gives
    the cosine similarity: the higher, the more similar.
    company: "tsmc", "mediatek" or "asml" to keep only that company's chunks.
    management_only: skip analysts' questions and investor relations staff.
    An analyst's question comes back with the management answer that follows it.
    """
    if vectors is None:
        vectors, chunks = get_index()
    q = embed([question], is_query=True)[0]
    scores = vectors @ q              # one similarity score per chunk
    order = np.argsort(-scores)       # chunk positions, highest score first

    results = []
    for i in order:
        c = chunks[i]
        if company is not None and c["company"] != company:
            continue
        if management_only and role(c) != "management":
            continue
        hit = dict(c)
        hit["score"] = float(scores[i])
        if role(c) == "analyst":
            hit["answer"] = answer_after(int(i), chunks)
        results.append(hit)
        if len(results) == k:
            break
    return results


# Words too common to help a keyword search.
STOPWORDS = set("""a an and are as at be been but by can could did do does for from had has
have how i if in into is it its me my not of on or our out so than that the their them then
there these they this those to up was we were what when where which who why will with would
you your about say said says too much many very more most some any all also just only each
other such both few no s t""".split())


def words(text):
    """Lowercase words and numbers, such as "2027" and "n2", without very common words."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def companies_named(question):
    """The companies a question names, e.g. ["asml"] for "What does ASML expect for 2027?"."""
    named = []
    for key, name in COMPANY_NAMES.items():
        if re.search(r"\b" + name.lower() + r"\b", question.lower()):
            named.append(key)
    return named


def keyword_search(question, chunks, k=5, management_only=False):
    """Return the k chunks that share the most telling words with the question, best first.

    The meaning-based search can miss an exact word such as a year ("2027") or a
    name. This search (BM25) only counts words: a chunk gets points for every
    question word it contains, more for rare words than for common ones, and a
    little less when the chunk is long. The score is not comparable with the
    meaning-based score. If the question names companies, only their chunks count.
    """
    named = companies_named(question)
    k1, b = 1.5, 0.75
    docs = [words(passage_text(c)) for c in chunks]
    average_length = sum(len(d) for d in docs) / len(docs)
    doc_count = {}                       # how many chunks contain each word
    for d in docs:
        for w in set(d):
            doc_count[w] = doc_count.get(w, 0) + 1

    # Once the chunks are limited to the named companies, their names add nothing.
    question_words = set(words(question)) - set(COMPANY_NAMES[key].lower() for key in named)
    scored = []
    for i, d in enumerate(docs):
        if management_only and role(chunks[i]) != "management":
            continue
        if named and chunks[i]["company"] not in named:
            continue
        counts = {}
        for w in d:
            counts[w] = counts.get(w, 0) + 1
        score = 0.0
        for w in question_words:
            tf = counts.get(w, 0)
            if tf == 0:
                continue
            rarity = math.log(1 + (len(docs) - doc_count[w] + 0.5) / (doc_count[w] + 0.5))
            score += rarity * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / average_length))
        if score > 0:
            scored.append((score, i))
    scored.sort(reverse=True)

    results = []
    for score, i in scored[:k]:
        hit = dict(chunks[i])
        hit["score"] = round(score, 3)
        results.append(hit)
    return results


def show(results):
    """Print where each match came from and how it starts."""
    rank = 1
    for r in results:
        company = COMPANY_NAMES.get(r["company"], r["company"])
        speaker = r["speaker"].split(" - ")[0]
        pages = str(r["page_start"])
        if r["page_end"] != r["page_start"]:
            pages = pages + "-" + str(r["page_end"])
        print(str(rank) + ".", "分數", round(r["score"], 3), "|", company, r["period"],
              "|", r["section"], "|", ROLE_NAMES[role(r)], "|", speaker, "| 第", pages, "頁")
        preview = " ".join(r["text"].split())[:160]
        print("   " + preview + " ...")
        answer = r.get("answer")
        if answer is not None:
            who = answer["speaker"].split(" - ")[0]
            text = " ".join(answer["text"].split())[:160]
            print("   ↳ 回答（" + who + "，第 " + str(answer["page_start"]) + " 頁）：" + text + " ...")
        rank += 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "build":
        print("重建向量索引（大約 15 秒）")
        build_index()
    else:
        if args:
            question = args[0]
        else:
            question = "What does management expect for AI demand next year?"
        k = 5
        if len(args) > 1:
            k = int(args[1])
        vectors, chunks = get_index()
        print("問題：", question)
        show(search(question, k=k, vectors=vectors, chunks=chunks))
