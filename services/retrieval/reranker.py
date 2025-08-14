from typing import List, Tuple
import numpy as np
from sentence_transformers import CrossEncoder

class CrossReranker:
    """
    MS MARCO mini cross-encoder for reranking.
    Model: cross-encoder/ms-marco-MiniLM-L-6-v2
    Returns (index, score) where score is normalized to [0,1] via sigmoid.
    """
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[str], top_k: int) -> List[Tuple[int, float]]:
        if not candidates:
            return []
        pairs = [[query, c] for c in candidates]
        raw = np.asarray(self.model.predict(pairs), dtype="float32")
        probs = 1.0 / (1.0 + np.exp(-raw))  # sigmoid to [0,1]
        order = np.argsort(-probs)[:top_k]
        return [(int(i), float(probs[i])) for i in order]
