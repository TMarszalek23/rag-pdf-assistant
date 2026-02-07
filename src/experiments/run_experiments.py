import json
import csv
from pathlib import Path
import time

from src.core.config import CONFIG
from src.core.embeddings import Embedder
from src.core.store import RagStore
from src.core.llm import OllamaClient
from src.core.retrievers import SimilarityRetriever, MMRRetriever
from src.core.rag_pipeline import RagPipeline

TESTSET_PATH = Path("data/testset.json")
OUT_PATH = Path("outputs/experiment_results.csv")

def main():
    print("[INFO] Loading testset...")
    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))

    store = RagStore()
    if store.index is None or not store.chunks:
        print("[ERROR] No vector DB found. Upload a PDF in the app first.")
        return

    embedder = Embedder(CONFIG.embed_model_name)
    llm = OllamaClient(CONFIG.ollama_base_url)

    configs = [
        {"model": "llama3",  "prompt": "strict",  "retriever": "similarity"},
        {"model": "llama3",  "prompt": "fewshot", "retriever": "mmr"},
        {"model": "mistral", "prompt": "strict",  "retriever": "similarity"},
        {"model": "mistral", "prompt": "fewshot", "retriever": "mmr"},
    ]

    rows = []
    for cfg in configs:
        if cfg["retriever"] == "mmr":
            retriever = MMRRetriever(store, embedder)
        else:
            retriever = SimilarityRetriever(store, embedder)

        rag = RagPipeline(retriever, llm)

        for item in testset:
            t0 = time.time()
            ans, sources, _ = rag.answer(
                question=item["question"],
                model=cfg["model"],
                prompt_variant=cfg["prompt"],
                top_k=3,
                max_new_tokens=120,
                temperature=0.2
            )
            dt = time.time() - t0

            rows.append({
                "model": cfg["model"],
                "prompt": cfg["prompt"],
                "retriever": cfg["retriever"],
                "question_id": item["id"],
                "latency_sec": round(dt, 2),
                "sources_count": len(sources),
                "answer_len": len(ans or "")
            })

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Saved: {OUT_PATH.resolve()}")

if __name__ == "__main__":
    main()
