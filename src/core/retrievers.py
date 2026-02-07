from typing import List, Dict, Any
import numpy as np

class SimilarityRetriever:
    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, k: int) -> List[Dict[str, Any]]:
        if self.store.index is None or not self.store.chunks:
            return []
        q = self.embedder.encode([query]).astype(np.float32)
        _, I = self.store.index.search(q, k=min(k, len(self.store.chunks)))
        return [self.store.chunks[i] for i in I[0].tolist() if 0 <= i < len(self.store.chunks)]

class MMRRetriever:
    """
    Prosty MMR: bierze więcej kandydatów z FAISS, potem wybiera różnorodne.
    """
    def __init__(self, store, embedder, lambda_mult: float = 0.7):
        self.store = store
        self.embedder = embedder
        self.lambda_mult = lambda_mult

    def retrieve(self, query: str, k: int, fetch_k: int = 20) -> List[Dict[str, Any]]:
        if self.store.index is None or not self.store.chunks:
            return []

        q = self.embedder.encode([query]).astype(np.float32)
        _, I = self.store.index.search(q, k=min(fetch_k, len(self.store.chunks)))
        candidates_idx = [i for i in I[0].tolist() if 0 <= i < len(self.store.chunks)]
        if not candidates_idx:
            return []

        # embed candidate texts
        cand_texts = [self.store.chunks[i]["text"] for i in candidates_idx]
        cand_emb = self.embedder.encode(cand_texts).astype(np.float32)
        qv = q[0]

        # cosine sim
        def cos(a, b):
            a = a / (np.linalg.norm(a) + 1e-9)
            b = b / (np.linalg.norm(b) + 1e-9)
            return float(np.dot(a, b))

        selected = []
        selected_emb = []

        # start with best similarity to query
        sims = [cos(qv, v) for v in cand_emb]
        best = int(np.argmax(sims))
        selected.append(candidates_idx[best])
        selected_emb.append(cand_emb[best])

        while len(selected) < min(k, len(candidates_idx)):
            mmr_scores = []
            for idx_pos, doc_idx in enumerate(candidates_idx):
                if doc_idx in selected:
                    mmr_scores.append(-1e9)
                    continue
                rel = cos(qv, cand_emb[idx_pos])
                div = max(cos(cand_emb[idx_pos], se) for se in selected_emb) if selected_emb else 0.0
                score = self.lambda_mult * rel - (1 - self.lambda_mult) * div
                mmr_scores.append(score)

            pick_pos = int(np.argmax(mmr_scores))
            picked_doc_idx = candidates_idx[pick_pos]
            selected.append(picked_doc_idx)
            selected_emb.append(cand_emb[pick_pos])

        return [self.store.chunks[i] for i in selected]
