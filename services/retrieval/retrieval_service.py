"""
Retrieval Service

Orchestrates hybrid search combining BM25 and dense vector retrieval
with cross-encoder reranking. Provides unified interface for evidence
retrieval in the agentic ingredient analysis workflow.
"""

import logging
import time
from typing import Dict, List, Any, Optional, Union
from .bm25_index import BM25Index
from .dense_index import DenseIndex
from .reranker import CrossEncoderReranker
from ..config import Config
from ..metrics import MetricsService

logger = logging.getLogger(__name__)

class RetrievalService:
    """
    Hybrid retrieval service combining sparse (BM25) and dense (vector) search
    with cross-encoder reranking for optimal evidence retrieval.
    """
    
    def __init__(self):
        self.config = Config()
        self.metrics = MetricsService()
        
        # Initialize indices
        self.bm25_index = BM25Index()
        self.dense_index = DenseIndex()
        self.reranker = CrossEncoderReranker()
        
        # Configuration
        self.max_results = self.config.get('MAX_RETRIEVAL_RESULTS', 20)
        self.default_dense_weight = 0.6
        self.default_sparse_weight = 0.4
        
        # Index status
        self._bm25_loaded = False
        self._dense_loaded = False
        
        # Load indices if they exist
        self._initialize_indices()
    
    def _initialize_indices(self):
        """Initialize search indices."""
        try:
            # Load BM25 index
            if self.bm25_index.load_index():
                self._bm25_loaded = True
                doc_count = len(self.bm25_index.documents)
                self.metrics.set_index_size('bm25', doc_count)
                logger.info(f"BM25 index loaded with {doc_count} documents")
            else:
                logger.warning("BM25 index not found - sparse search disabled")
            
            # Load dense index
            if self.dense_index.load_index():
                self._dense_loaded = True
                doc_count = self.dense_index.get_document_count()
                self.metrics.set_index_size('dense', doc_count)
                logger.info(f"Dense index loaded with {doc_count} documents")
            else:
                logger.warning("Dense index not found - vector search disabled")
                
        except Exception as e:
            logger.error(f"Index initialization failed: {str(e)}")
    
    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        search_mode: str = 'hybrid',
        dense_weight: float = None,
        sparse_weight: float = None,
        enable_reranking: bool = True,
        rerank_top_k: int = 10,
        min_score: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search with optional reranking.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
            search_mode: 'hybrid', 'dense', 'sparse', 'dense_heavy', 'sparse_heavy'
            dense_weight: Weight for dense search results (0-1)
            sparse_weight: Weight for sparse search results (0-1)
            enable_reranking: Whether to apply cross-encoder reranking
            rerank_top_k: Number of results to rerank
            min_score: Minimum relevance score threshold
        
        Returns:
            List of search results with relevance scores
        """
        if not query or not query.strip():
            return []
        
        start_time = time.time()
        
        try:
            # Set defaults
            max_results = max_results or self.max_results
            dense_weight = dense_weight or self.default_dense_weight
            sparse_weight = sparse_weight or self.default_sparse_weight
            
            # Normalize weights
            total_weight = dense_weight + sparse_weight
            if total_weight > 0:
                dense_weight = dense_weight / total_weight
                sparse_weight = sparse_weight / total_weight
            
            # Adjust search mode
            results = []
            
            if search_mode == 'hybrid':
                results = self._hybrid_search(query, max_results, dense_weight, sparse_weight)
            elif search_mode == 'dense' or search_mode == 'dense_heavy':
                if self._dense_loaded:
                    results = self._dense_search(query, max_results)
                else:
                    logger.warning("Dense search requested but index not loaded")
                    results = self._sparse_search(query, max_results) if self._bm25_loaded else []
            elif search_mode == 'sparse' or search_mode == 'sparse_heavy':
                if self._bm25_loaded:
                    results = self._sparse_search(query, max_results)
                else:
                    logger.warning("Sparse search requested but index not loaded")
                    results = self._dense_search(query, max_results) if self._dense_loaded else []
            else:
                # Default to hybrid
                results = self._hybrid_search(query, max_results, dense_weight, sparse_weight)
            
            # Filter by minimum score
            if min_score > 0.0:
                results = [r for r in results if r.get('score', 0) >= min_score]
            
            # Apply reranking if enabled
            if enable_reranking and results and len(results) > 1:
                rerank_count = min(rerank_top_k, len(results))
                results = self._rerank_results(query, results[:rerank_count])
            
            # Record metrics
            duration = time.time() - start_time
            self.metrics.record_retrieval_duration(search_mode, duration)
            
            logger.debug(f"Search completed: {len(results)} results in {duration:.2f}s")
            return results[:max_results]
            
        except Exception as e:
            logger.error(f"Search failed for query '{query[:50]}...': {str(e)}")
            return []
    
    def _hybrid_search(
        self, 
        query: str, 
        max_results: int, 
        dense_weight: float, 
        sparse_weight: float
    ) -> List[Dict[str, Any]]:
        """Perform hybrid search combining dense and sparse results."""
        
        # Get results from both indices
        dense_results = []
        sparse_results = []
        
        if self._dense_loaded and dense_weight > 0:
            dense_results = self._dense_search(query, max_results * 2)
        
        if self._bm25_loaded and sparse_weight > 0:
            sparse_results = self._sparse_search(query, max_results * 2)
        
        # If only one type available, return those results
        if not dense_results:
            return sparse_results[:max_results]
        if not sparse_results:
            return dense_results[:max_results]
        
        # Combine and reweight results
        combined_results = self._combine_search_results(
            dense_results, sparse_results, dense_weight, sparse_weight
        )
        
        return combined_results[:max_results]
    
    def _dense_search(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Perform dense vector search."""
        if not self._dense_loaded:
            return []
        
        try:
            return self.dense_index.search(query, max_results)
        except Exception as e:
            logger.error(f"Dense search failed: {str(e)}")
            return []
    
    def _sparse_search(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Perform sparse BM25 search."""
        if not self._bm25_loaded:
            return []
        
        try:
            return self.bm25_index.search(query, max_results)
        except Exception as e:
            logger.error(f"Sparse search failed: {str(e)}")
            return []
    
    def _combine_search_results(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]], 
        dense_weight: float,
        sparse_weight: float
    ) -> List[Dict[str, Any]]:
        """Combine and reweight search results from multiple sources."""
        
        # Create result map by document ID
        result_map = {}
        
        # Add dense results
        for result in dense_results:
            doc_id = result.get('id', '')
            if doc_id:
                result_copy = result.copy()
                result_copy['dense_score'] = result.get('score', 0.0)
                result_copy['score'] = result.get('score', 0.0) * dense_weight
                result_copy['sources'] = ['dense']
                result_map[doc_id] = result_copy
        
        # Add/update with sparse results
        for result in sparse_results:
            doc_id = result.get('id', '')
            if doc_id:
                if doc_id in result_map:
                    # Combine scores
                    result_map[doc_id]['sparse_score'] = result.get('score', 0.0)
                    result_map[doc_id]['score'] += result.get('score', 0.0) * sparse_weight
                    result_map[doc_id]['sources'].append('sparse')
                else:
                    # New sparse-only result
                    result_copy = result.copy()
                    result_copy['sparse_score'] = result.get('score', 0.0)
                    result_copy['score'] = result.get('score', 0.0) * sparse_weight
                    result_copy['sources'] = ['sparse']
                    result_map[doc_id] = result_copy
        
        # Sort by combined score
        combined_results = sorted(
            result_map.values(),
            key=lambda x: x.get('score', 0.0),
            reverse=True
        )
        
        return combined_results
    
    def _rerank_results(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply cross-encoder reranking to results."""
        if not results or len(results) <= 1:
            return results
        
        try:
            # Prepare texts for reranking
            query_doc_pairs = []
            for result in results:
                content = result.get('content', result.get('text', ''))
                if content:
                    query_doc_pairs.append((query, content))
            
            if not query_doc_pairs:
                return results
            
            # Get reranking scores
            rerank_scores = self.reranker.rerank(query_doc_pairs)
            
            # Update results with rerank scores
            reranked_results = []
            for i, result in enumerate(results):
                if i < len(rerank_scores):
                    result_copy = result.copy()
                    result_copy['original_score'] = result_copy.get('score', 0.0)
                    result_copy['rerank_score'] = rerank_scores[i]
                    result_copy['score'] = rerank_scores[i]  # Use rerank score as final score
                    reranked_results.append(result_copy)
            
            # Sort by rerank score
            reranked_results.sort(key=lambda x: x.get('rerank_score', 0.0), reverse=True)
            
            logger.debug(f"Reranked {len(reranked_results)} results")
            return reranked_results
            
        except Exception as e:
            logger.error(f"Reranking failed: {str(e)}")
            return results
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Add documents to both indices.
        
        Args:
            documents: List of document dictionaries
        
        Returns:
            Boolean indicating success
        """
        try:
            success = True
            
            # Add to BM25 index
            if self.bm25_index.add_documents(documents):
                self._bm25_loaded = True
                doc_count = len(self.bm25_index.documents)
                self.metrics.set_index_size('bm25', doc_count)
            else:
                success = False
            
            # Add to dense index
            if self.dense_index.add_documents(documents):
                self._dense_loaded = True
                doc_count = self.dense_index.get_document_count()
                self.metrics.set_index_size('dense', doc_count)
            else:
                success = False
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to add documents: {str(e)}")
            return False
    
    def save_indices(self) -> bool:
        """Save both indices to disk."""
        try:
            bm25_saved = self.bm25_index.save_index()
            dense_saved = self.dense_index.save_index()
            
            return bm25_saved and dense_saved
            
        except Exception as e:
            logger.error(f"Failed to save indices: {str(e)}")
            return False
    
    def rebuild_indices(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Rebuild both indices from scratch.
        
        Args:
            documents: List of all documents to index
        
        Returns:
            Boolean indicating success
        """
        try:
            logger.info(f"Rebuilding indices with {len(documents)} documents")
            
            # Clear existing indices
            self.bm25_index.clear()
            self.dense_index.clear()
            
            # Add documents
            success = self.add_documents(documents)
            
            if success:
                # Save indices
                success = self.save_indices()
            
            if success:
                logger.info("Indices rebuilt successfully")
            else:
                logger.error("Index rebuild failed")
            
            return success
            
        except Exception as e:
            logger.error(f"Index rebuild failed: {str(e)}")
            return False
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the search indices."""
        stats = {
            'bm25_loaded': self._bm25_loaded,
            'dense_loaded': self._dense_loaded,
            'bm25_doc_count': 0,
            'dense_doc_count': 0,
            'total_documents': 0
        }
        
        try:
            if self._bm25_loaded:
                stats['bm25_doc_count'] = len(self.bm25_index.documents)
            
            if self._dense_loaded:
                stats['dense_doc_count'] = self.dense_index.get_document_count()
            
            # Total unique documents
            all_doc_ids = set()
            if self._bm25_loaded:
                all_doc_ids.update(self.bm25_index.get_document_ids())
            if self._dense_loaded:
                all_doc_ids.update(self.dense_index.get_document_ids())
            
            stats['total_documents'] = len(all_doc_ids)
            
        except Exception as e:
            logger.error(f"Failed to get index stats: {str(e)}")
        
        return stats
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check of retrieval system."""
        health = {
            'healthy': True,
            'indices_loaded': self._bm25_loaded or self._dense_loaded,
            'bm25_available': self._bm25_loaded,
            'dense_available': self._dense_loaded,
            'reranker_available': self.reranker.is_loaded(),
            'errors': []
        }
        
        # Test basic functionality
        try:
            if health['indices_loaded']:
                test_results = self.search("test query", max_results=1)
                health['search_functional'] = True
            else:
                health['healthy'] = False
                health['errors'].append("No search indices loaded")
                
        except Exception as e:
            health['healthy'] = False
            health['search_functional'] = False
            health['errors'].append(f"Search test failed: {str(e)}")
        
        return health
