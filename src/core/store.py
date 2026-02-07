import os
from typing import List, Dict, Any, Optional
import numpy as np
import faiss

from .config import CONFIG
from .utils import ensure_dir, load_json, save_json

class RagStore:
    """
    Persist:
    - seen_files: [{hash,name,size}]
    - chunks: [{id,text,source,page,chunk_id}]
    - faiss index: vectors float32
    """
    def __init__(self):
        ensure_dir(CONFIG.db_dir)
        self.seen_files: List[Dict[str, Any]] = load_json(CONFIG.seen_files_path, [])
        self.chunks: List[Dict[str, Any]] = load_json(CONFIG.chunks_path, [])
        self.index: Optional[faiss.Index] = None
        if os.path.exists(CONFIG.index_path):
            self.index = faiss.read_index(CONFIG.index_path)

    def save_all(self):
        save_json(CONFIG.seen_files_path, self.seen_files)
        save_json(CONFIG.chunks_path, self.chunks)
        if self.index is not None:
            faiss.write_index(self.index, CONFIG.index_path)

    def reset(self):
        self.seen_files, self.chunks, self.index = [], [], None
        for p in [CONFIG.seen_files_path, CONFIG.chunks_path, CONFIG.index_path]:
            if os.path.exists(p):
                os.remove(p)

    def has_hash(self, file_hash: str) -> bool:
        return any(f["hash"] == file_hash for f in self.seen_files)

    def add_file(self, file_hash: str, name: str, size: int):
        self.seen_files.append({"hash": file_hash, "name": name, "size": size})

    def add_chunks(self, items: List[Dict[str, Any]], embeddings: np.ndarray):
        if not items:
            return

        embeddings = np.asarray(embeddings, dtype=np.float32)
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        start_id = len(self.chunks)
        for i, it in enumerate(items):
            it["id"] = start_id + i
            self.chunks.append(it)

        self.index.add(embeddings)
