"""
Retrieval system for SkinScope AI.

Provides hybrid search capabilities combining BM25 sparse retrieval
with dense vector search and cross-encoder reranking for optimal
evidence retrieval in ingredient analysis.
"""

from .retrieval_service import RetrievalService
from .bm25_index import BM25Index
from .dense_index import DenseIndex
from .reranker import CrossEncoderReranker

__all__ = [
    'RetrievalService',
    'BM25Index', 
    'DenseIndex',
    'CrossEncoderReranker'
]
