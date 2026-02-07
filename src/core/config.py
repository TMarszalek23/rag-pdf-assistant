from dataclasses import dataclass

@dataclass(frozen=True)
class AppConfig:
    app_title: str = "📄 RAG PDF Assistant (Ollama)"
    db_dir: str = "rag_db"
    seen_files_path: str = "rag_db/seen_files.json"
    chunks_path: str = "rag_db/chunks.json"
    index_path: str = "rag_db/index.faiss"

    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Ollama models (punkt 8: różne LLM)
    ollama_base_url: str = "http://localhost:11434"
    llm_model_a: str = "llama3"
    llm_model_b: str = "mistral"

    # defaults
    default_chunk_size: int = 900
    default_overlap: int = 150
    default_top_k: int = 4
    default_max_new_tokens: int = 220

CONFIG = AppConfig()
