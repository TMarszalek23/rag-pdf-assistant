from typing import Dict, Any, List, Tuple
from .utils import md5_bytes
from .pdf import extract_pdf_pages
from .chunking import chunk_text
from .prompts import format_context, build_prompt

class PdfIngestor:
    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder

    def ingest(self, file_name: str, file_bytes: bytes, chunk_size: int, overlap: int) -> Dict[str, Any]:
        file_hash = md5_bytes(file_bytes)
        size = len(file_bytes)

        if self.store.has_hash(file_hash):
            return {"status": "skipped", "name": file_name}

        pages = extract_pdf_pages(file_bytes)
        items: List[Dict[str, Any]] = []

        for page_no, text in pages:
            for j, ch in enumerate(chunk_text(text, chunk_size, overlap)):
                items.append({"text": ch, "source": file_name, "page": page_no, "chunk_id": j})

        if items:
            emb = self.embedder.encode([x["text"] for x in items])
            self.store.add_chunks(items, emb)

        self.store.add_file(file_hash, file_name, size)
        self.store.save_all()
        return {"status": "added", "name": file_name, "chunks": len(items)}

class RagPipeline:
    def __init__(self, retriever, llm_client):
        self.retriever = retriever
        self.llm = llm_client

    def answer(
        self,
        question: str,
        model: str,
        prompt_variant: str,
        top_k: int,
        max_new_tokens: int,
        temperature: float = 0.2
    ) -> Tuple[str, List[str], List[Dict[str, Any]]]:
        chunks = self.retriever.retrieve(question, k=top_k)
        context = format_context(chunks)
        prompt = build_prompt(prompt_variant, question, context)
        answer = self.llm.generate(model=model, prompt=prompt, max_tokens=max_new_tokens, temperature=temperature)

        sources = []
        seen = set()
        for c in chunks:
            s = f"{c['source']} | page {c.get('page')} | chunk {c.get('chunk_id')}"
            if s not in seen:
                seen.add(s)
                sources.append(s)

        return answer, sources, chunks
