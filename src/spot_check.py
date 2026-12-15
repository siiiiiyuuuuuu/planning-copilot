"""Print 10 random chunks from a .jsonl file so a person can check them."""
import json
import random
import sys

path = sys.argv[1]

chunks = []
with open(path, encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

random.seed(1)
sample = random.sample(chunks, 10)

for c in sample:
    print("=====", c["chunk_id"])
    print("section:", c["section"], "| speaker:", c["speaker"])
    print("pages  :", c["page_start"], "-", c["page_end"])
    print("START  :", c["text"][:150])
    print("END    :", c["text"][-150:])
    print()