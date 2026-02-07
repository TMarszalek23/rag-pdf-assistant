import json
import os
from collections import Counter
import re
from pathlib import Path

CHUNKS_PATH = Path("rag_db/chunks.json")
OUT_PATH = Path("outputs/analysis.json")

STOPWORDS = set("""
a an the and or but if then else of in on at for to from by with without into over under
is are was were be been being as it this that these those
i you he she they we my your his her their our
""".split())

def tokenize(text: str):
    text = text.lower()
    words = re.findall(r"[a-zA-Z]+", text)
    return [w for w in words if w not in STOPWORDS and len(w) > 2]

def main():
    print("[INFO] Starting corpus analysis...")

    if not CHUNKS_PATH.exists():
        print(f"[ERROR] {CHUNKS_PATH} not found.")
        print("Upload at least one PDF in the Streamlit app first (so chunks are created).")
        return

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if not chunks:
        print("[ERROR] chunks.json exists but is empty. Upload PDF again or Reset DB and re-upload.")
        return

    os.makedirs("outputs", exist_ok=True)

    sources = [c.get("source", "unknown") for c in chunks]
    unique_sources = sorted(set(sources))

    lengths = [len(c.get("text", "")) for c in chunks]
    total_chars = sum(lengths)

    all_tokens = []
    for c in chunks:
        all_tokens.extend(tokenize(c.get("text", "")))
    token_counts = Counter(all_tokens)

    report = {
        "documents_count": len(unique_sources),
        "documents": unique_sources,
        "chunks_count": len(chunks),
        "total_characters": total_chars,
        "chunk_length": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "avg": (sum(lengths) / len(lengths)) if lengths else 0,
        },
        "top_terms": token_counts.most_common(20),
        "vocab_size": len(token_counts),
    }

    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved analysis to: {OUT_PATH.resolve()}")

if __name__ == "__main__":
    main()
