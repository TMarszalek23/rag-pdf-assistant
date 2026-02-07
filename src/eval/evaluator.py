import json
import csv
from pathlib import Path

from src.core.config import CONFIG
from src.core.embeddings import Embedder
from src.core.store import RagStore
from src.core.llm import OllamaClient
from src.core.retrievers import SimilarityRetriever
from src.core.rag_pipeline import RagPipeline

TESTSET_PATH = Path("data/testset.json")
OUT_PATH = Path("outputs/results.csv")

def keyword_score(answer: str, keywords):
    answer = (answer or "").lower()
    hits = sum(1 for k in keywords if k.lower() in answer)
    return hits / len(keywords) if keywords else 0.0

def main():
    print("[INFO] Loading testset...")
    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))

    store = RagStore()
    if store.index is None or not store.chunks:
        print("[ERROR] No vector DB found. Upload a PDF in the app first.")
        return

    embedder = Embedder(CONFIG.embed_model_name)
    retriever = SimilarityRetriever(store, embedder)
    llm = OllamaClient(CONFIG.ollama_base_url)
    rag = RagPipeline(retriever, llm)

    rows = []
    for item in testset:
        ans, sources, _ = rag.answer(
            question=item["question"],
            model=CONFIG.llm_model_a,
            prompt_variant="strict",
            top_k=3,
            max_new_tokens=120,
            temperature=0.2
        )

        score = keyword_score(ans, item.get("expected_keywords", []))
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "score": round(score, 3),
            "sources_count": len(sources),
            "answer_preview": (ans[:180].replace("\n", " ") + "...") if len(ans) > 180 else ans.replace("\n", " ")
        })

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    avg_score = sum(r["score"] for r in rows) / len(rows)
    avg_sources = sum(r["sources_count"] for r in rows) / len(rows)

    print(f"[OK] Saved: {OUT_PATH.resolve()}")
    print(f"[INFO] Avg keyword score: {avg_score:.3f}")
    print(f"[INFO] Avg sources count: {avg_sources:.2f}")

if __name__ == "__main__":
    main()
