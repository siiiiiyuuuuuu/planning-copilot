"""Split an earnings-call transcript into chunks by speaker."""
import json
import sys
from collections import Counter
from pathlib import Path

from parse_pdf import read_pages

MAX_CHARS = 1500
MIN_CHARS = 100
ASML_SPEAKERS = ("Christophe Fouquet", "Roger Dassen")

def find_footer(pages):
    """Return the lines that appear on almost every page."""
    seen_on = Counter()
    for p in pages:
        page_lines = set()
        for line in p["text"].split("\n"):
            page_lines.add(line.strip())
        for line in page_lines:
            seen_on[line] += 1

    footer = set()
    for line, n in seen_on.items():
        if n >= 0.9 * len(pages):
            footer.add(line)
    return footer


def has_chinese(line):
    """True if the line contains any Chinese character."""
    for ch in line:
        if "\u4e00" <= ch <= "\u9fff":
            return True
    return False


def read_lines(pages, footer):
    """Return every useful line as (page number, text)."""
    lines = []
    for p in pages:
        for line in p["text"].split("\n"):
            line = line.strip()
            if line.isdigit():
                continue
            if has_chinese(line):
                continue
            if line.startswith("Page ") and " of " in line:
                continue
            if line and line not in footer:
                lines.append((p["page"], line))
    return lines


def is_speaker(line):
    """True if this line is a speaker heading."""
    if line == "Operator":
        return True

    if line in ASML_SPEAKERS:
        return True

    if line.startswith("Q – ") or line.startswith("A – "):
        return True
    
    parts = line.split(" - ")
    if len(parts) >= 3:
        return True
    if line.endswith("Officer") or line.endswith("Director"):
        return len(line.split(", ")) == 2
    return False


def group_turns(lines):
    """Group the lines by speaker. One turn = one person speaking once."""
    turns = []
    section = None                                    
    for page, line in lines:
        marker = line.replace(" ", "")                
        if marker in ("PRESENTATION", "PREPAREDREMARKS", "Transcript"):                  
            section = "presentation"                  
        elif marker in ("QUESTIONSANDANSWERS", "[Q&A]"):         
            section = "qa"                            
        elif marker in ("DISCLAIMER", "-EndofQ&Asession-", "ForwardLookingStatements"):                  
            section = None                            
        elif section is None:                         
            pass                                      
        elif is_speaker(line):                        
            turns.append({"speaker": line, "section": section, "lines": []})   
        elif turns:
            turns[-1]["lines"].append((page, line))
    return turns


def split_turn(turn_lines):
    """Cut one turn into pieces of about MAX_CHARS characters."""
    pieces = []
    current = []
    size = 0
    for page, line in turn_lines:
        if current and size + len(line) > MAX_CHARS:
            pieces.append(current)
            current = []
            size = 0
        current.append((page, line))
        size += len(line)
    if current:
        pieces.append(current)
    return pieces


def make_chunks(pdf_path, turns):
    """Turn every piece into a chunk that knows where it came from."""
    name = Path(pdf_path).stem
    company, period, doc_type = name.split("_", 2)

    chunks = []
    for turn in turns:
        for piece in split_turn(turn["lines"]):
            texts = []
            for page, line in piece:
                texts.append(line)
            text = "\n".join(texts)
            if len(text) < MIN_CHARS:
                continue
            chunks.append({
                "chunk_id": name + "_" + str(len(chunks)),
                "company": company,
                "period": period,
                "doc_type": doc_type,
                "source_file": Path(pdf_path).name,
                "section": turn["section"],
                "speaker": turn["speaker"],
                "page_start": piece[0][0],
                "page_end": piece[-1][0],
                "text": text,
            })
    return chunks


if __name__ == "__main__":
    pdf_path = sys.argv[1]
    pages = read_pages(pdf_path)

    footer = find_footer(pages)
    print("Footer lines:", len(footer))

    lines = read_lines(pages, footer)
    print("Total lines:", len(lines))

    turns = group_turns(lines)
    print("Turns:", len(turns))
    for t in turns[:4]:
        print("  ", t["section"], "|", t["speaker"][:30], "|", len(t["lines"]), "lines")
    last = turns[-1]
    print("Last:", last["section"], "|", last["speaker"][:30], "|", len(last["lines"]), "lines")

    chunks = make_chunks(pdf_path, turns)
    print("Chunks:", len(chunks))
    first = chunks[1]
    for key in first:
        print("  ", key, ":", str(first[key])[:50])

    
    out_path = Path("data/processed") / (Path(pdf_path).stem + ".jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("Saved to", out_path)