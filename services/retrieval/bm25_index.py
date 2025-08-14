# services/retrieval/bm25_index.py
from typing import List, Tuple
from rank_bm25 import BM25Okapi
import re

def _tokenize(text: str) -> List[str]:
    # simple, robust tokenization
    text = text.lower()
    text = re.sub(r"[^a-z0-9\- ]+", " ", text)
    return text.split()

class BM25Index:
    def __init__(self):
        self._bm25 = None
        self._docs_tokens: List[List[str]] = []

    def build(self, texts: List[str]) -> None:
        self._docs_tokens = [_tokenize(t or "") for t in texts]
        self._bm25 = BM25Okapi(self._docs_tokens)

    def search(self, query: str, top_n: int = 50) -> List[Tuple[int, float]]:
        if not self._bm25:
            return []
        q_tokens = _tokenize(query or "")
        scores = self._bm25.get_scores(q_tokens)
        # Get top_n indices by score
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
        return [(i, float(scores[i])) for i in idxs]
