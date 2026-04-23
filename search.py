import faiss
import json
import numpy as np
import time
import re
from datetime import datetime
from utils import get_text_embedding

INDEX_FILE = "embeddings/faiss.index"
META_FILE = "embeddings/meta.json"

index = faiss.read_index(INDEX_FILE)

with open(META_FILE, "r") as f:
    metadata = json.load(f)

def parse_time_filters(query):
    q = query.lower()
    after = before = None

    m = re.search(r'after\s+(\d+)', q)
    if m:
        after = int(m.group(1))

    m = re.search(r'before\s+(\d+)', q)
    if m:
        before = int(m.group(1))

    m = re.search(r'between\s+(\d+)\s*and\s+(\d+)\s*sec', q)
    if m:
        after, before = int(m.group(1)), int(m.group(2))

    return after, before

def log_query(query, results):
    with open("logs.txt", "a") as f:
        f.write(f"{datetime.now()} | Query: {query} | Results: {len(results)}\n")


def search(query, k=5):
    start = time.time()

    query_emb = get_text_embedding(query).astype("float32")

    D, I = index.search(query_emb, k)

    after, before = parse_time_filters(query)

    results = []
    for idx, dist in zip(I[0], D[0]):
        t = metadata[idx]["timestamp"]

        if after is not None and t < after:
            continue
        if before is not None and t > before:
            continue

        results.append({
            "frame": metadata[idx]["frame"],
            "timestamp": t,
            "score": float(dist)
        })

    end = time.time()
    print(f"Query: '{query}' | Latency: {(end-start)*1000:.2f} ms")

    log_query(query, results)

    return results


if __name__ == "__main__":
    query = input("Enter query: ")

    results = search(query)

    print("\nResults:")
    for r in results:
        print(r)

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)