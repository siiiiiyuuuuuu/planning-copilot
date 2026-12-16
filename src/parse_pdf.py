"""Print the text of each page of a PDF, with its page number."""
import sys
from pathlib import Path

import pymupdf


def read_pages(pdf_path):
    """Return one dict per page: {"page": page number, "text": page text}."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            pages.append({"page": number, "text": text})
    return pages


if __name__ == "__main__":
    pdf_path = Path(sys.argv[1])
    pages = read_pages(pdf_path)

    for p in pages:
        print(f"===== {pdf_path.name} | page {p['page']} | {len(p['text'])} chars =====")
        print(p["text"][:500])
        print()

    print(f"Total pages: {len(pages)}")