"""Step 7: build a vector index of the transcript chunks, then search it.

Each chunk (one speaker's turn, cut to about 1,500 characters by chunker.py)
becomes a list of 384 numbers, called an embedding, that stands for its meaning.
A question becomes 384 numbers the same way. The chunks whose numbers point in
the most similar direction to the question's are the best matches.

Run from the project folder:
    python src/retriever.py                    build the index, then try one question
    python src/retriever.py "your question"    build the index, then try your question
"""
import json
import sys
from pathlib import Path

import numpy as np

PROCESSED = Path("data/processed")
INDEX_DIR = Path("data/index")
VECTORS_FILE = INDEX_DIR / "embeddings.npy"
CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"

# A small, free English embedding model that runs on a laptop CPU.
# It gives 384 numbers per text and reads up to 512 tokens, so even the
# longest chunk (about 1,500 characters, roughly 350 tokens) is not cut off.
MODEL_NAME = "BAAI/bge-small-en-v1.5"
# This model expects a question, but not a passage, to start with this sentence.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

COMPANY_NAMES = {"tsmc": "TSMC", "mediatek": "MediaTek", "asml": "ASML"}

_model = None


def get_model():
    """Load the embedding model the first time it is needed, then reuse it."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def load_chunks():
    """Read every chunk that chunker.py saved in data/processed."""
    files = sorted(PROCESSED.glob("*_transcript.jsonl"))
    files += sorted(PROCESSED.glob("*_prepared_remarks.jsonl"))
    chunks = []
    for path in files:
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
    return vectors, chunks


def load_index():
    """Read the vectors and chunks that build_index saved."""
    if not VECTORS_FILE.exists():
        raise SystemExit("還沒有索引：先跑一次 python src/retriever.py")
    vectors = np.load(VECTORS_FILE)
    chunks = []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return vectors, chunks


def search(question, k=5, company=None, vectors=None, chunks=None):
    """Return the k chunks closest in meaning to the question, best first.

    Every vector has length 1, so multiplying two of them (a dot product) gives
    the cosine similarity: close to 1 means very similar, close to 0 unrelated.
    company: "tsmc", "mediatek" or "asml" to keep only that company's chunks.
    """
    if vectors is None:
        vectors, chunks = load_index()
    q = embed([question], is_query=True)[0]
    scores = vectors @ q              # one similarity score per chunk
    order = np.argsort(-scores)       # chunk positions, highest score first

    results = []
    for i in order:
        c = chunks[i]
        if company is not None and c["company"] != company:
            continue
        hit = dict(c)
        hit["score"] = float(scores[i])
        results.append(hit)
        if len(results) == k:
            break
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
              "|", r["section"], "|", speaker, "| 第", pages, "頁")
        preview = " ".join(r["text"].split())[:160]
        print("   " + preview + " ...")
        rank += 1


if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = sys.argv[1]
    else:
        question = "What does management expect for AI demand next year?"

    print("建立向量索引（第一次會先下載模型，大約 130 MB）")
    vectors, chunks = build_index()
    print("完成：", len(chunks), "段，每段", vectors.shape[1], "個數字，存在", INDEX_DIR)
    print()
    print("問題：", question)
    show(search(question, k=3, vectors=vectors, chunks=chunks))
