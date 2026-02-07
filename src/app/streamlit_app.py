import sys
from pathlib import Path

# add project root to PYTHONPATH BEFORE importing from src.*
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.core.config import CONFIG
from src.core.embeddings import Embedder
from src.core.store import RagStore
from src.core.llm import OllamaClient
from src.core.retrievers import SimilarityRetriever, MMRRetriever
from src.core.rag_pipeline import PdfIngestor, RagPipeline
st.set_page_config(page_title=CONFIG.app_title, layout="wide")
st.title(CONFIG.app_title)
st.caption("Upload PDFs → embeddings + FAISS → ask questions (Ollama) with sources.")

store = RagStore()
embedder = Embedder(CONFIG.embed_model_name)
ollama = OllamaClient(CONFIG.ollama_base_url)

with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("Ingestion")
    chunk_size = st.slider("Chunk size", 300, 1500, CONFIG.default_chunk_size, 50)
    overlap = st.slider("Overlap", 0, 400, CONFIG.default_overlap, 10)

    st.subheader("Retrieval")
    retriever_type = st.selectbox("Retriever", ["similarity", "mmr"])
    top_k = st.slider("Top-K", 1, 10, CONFIG.default_top_k, 1)

    st.subheader("Prompt")
    prompt_variant = st.selectbox("Prompt variant", ["strict", "fewshot"])

    st.subheader("LLM (Ollama)")
    model = st.selectbox("Model", [CONFIG.llm_model_a, CONFIG.llm_model_b])
    max_new_tokens = st.slider("Max new tokens", 64, 512, CONFIG.default_max_new_tokens, 16)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

    st.divider()
    st.subheader("📚 Knowledge base")
    st.write(f"Documents: **{len(store.seen_files)}**")
    st.write(f"Chunks: **{len(store.chunks)}**")

    if st.button("🧹 Reset DB", use_container_width=True):
        store.reset()
        st.success("DB reset. Refresh page (F5).")

    with st.expander("Files"):
        for f in store.seen_files:
            st.write(f"- {f['name']}")

ingestor = PdfIngestor(store, embedder)

st.subheader("1) Upload PDFs")
files = st.file_uploader("Select PDF files", type=["pdf"], accept_multiple_files=True)
if files:
    with st.spinner("Indexing documents..."):
        for f in files:
            res = ingestor.ingest(f.name, f.read(), chunk_size, overlap)
            if res["status"] == "added":
                st.success(f"✅ Added: {res['name']} (chunks: {res['chunks']})")
            else:
                st.info(f"ℹ️ Skipped: {res['name']}")

st.divider()
st.subheader("2) Ask questions")
question = st.text_input("Question", placeholder="e.g. What does the document say about ...?")

if retriever_type == "mmr":
    retriever = MMRRetriever(store, embedder)
else:
    retriever = SimilarityRetriever(store, embedder)

rag = RagPipeline(retriever, ollama)

col1, col2 = st.columns([2, 1], vertical_alignment="top")

if question:
    if store.index is None or not store.chunks:
        st.warning("Upload at least one PDF first.")
    else:
        with st.spinner("Generating answer..."):
            ans, sources, chunks = rag.answer(
                question=question,
                model=model,
                prompt_variant=prompt_variant,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        with col1:
            st.markdown("### 🧠 Answer")
            st.success(ans)

            st.markdown("### 📌 Sources")
            if sources:
                for s in sources:
                    st.write(f"- {s}")
            else:
                st.write("No sources.")

        with col2:
            st.markdown("### 🔎 Retrieved context")
            for i, c in enumerate(chunks, 1):
                with st.expander(f"{i}. {c['source']} p.{c.get('page')} c{c.get('chunk_id')}"):
                    st.write(c["text"])
