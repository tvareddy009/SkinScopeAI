"""
Hybrid retrieval public API for SkinScope AI.
BM25 (sparse) ∪ Dense (FAISS) → Cross-encoder rerank.
"""

from .retrieval_service import build_indices, rebuild_indices, search_evidence
from .bm25_index import BM25Index
from .dense_index import DenseIndex
from .reranker import CrossReranker

__all__ = [
    
]
