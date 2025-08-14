# services/retrieval/dense_index.py
from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class DenseIndex:
    """
    Cosine similarity retrieval via inner-product on L2-normalized vectors.
    Model: sentence-transformers/all-MiniLM-L6-v2 (384-dim)
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.dim = 0
        self.texts: List[str] = []

    def _encode(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(embs, dtype="float32")

    def build(self, texts: List[str]) -> None:
        self.texts = texts
        if not texts:
            self.index = None
            self.dim = 0
            return
        vecs = self._encode(texts)
        self.dim = vecs.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vecs)

    def search(self, query: str, top_n: int = 50) -> List[Tuple[int, float]]:
        if self.index is None or not query:
            return []
        q = self._encode([query])
        sims, idxs = self.index.search(q, top_n)
        return [(int(i), float(s)) for i, s in zip(idxs[0], sims[0])]
