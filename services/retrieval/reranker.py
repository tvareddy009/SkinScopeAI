"""
Cross-Encoder Reranker

Reranks search results using cross-encoder models for improved
relevance scoring. Provides final ranking based on query-document
interaction modeling for ingredient analysis tasks.
"""

import logging
import time
from typing import List, Tuple, Optional
import torch
from sentence_transformers import CrossEncoder
from ..config import Config
from ..metrics import MetricsService

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    """
    Cross-encoder based reranking for improving search result quality.
    Uses pre-trained models fine-tuned on passage ranking tasks.
    """
    
    def __init__(self):
        self.config = Config()
        self.metrics = MetricsService()
        
        # Configuration
        self.model_name = self.config.get('RERANKER_MODEL', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
        self.max_length = 512
        self.batch_size = 32
        
        # Model components
        self.model = None
        self.device = None
        
        # Performance settings
        self._setup_device()
        self._initialize_model()
    
    def _setup_device(self):
        """Setup compute device for inference."""
        try:
            if torch.cuda.is_available():
                self.device = 'cuda'
                logger.info("Using GPU for reranking")
            else:
                self.device = 'cpu'
                logger.info("Using CPU for reranking")
        except Exception:
            self.device = 'cpu'
            logger.info("Defaulting to CPU for reranking")
    
    def _initialize_model(self):
        """Initialize cross-encoder model."""
        try:
            logger.info(f"Loading cross-encoder model: {self.model_name}")
            
            self.model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=self.device
            )
            
            # Set to evaluation mode
            self.model.model.eval()
            
            logger.info("Cross-encoder model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load cross-encoder model: {str(e)}")
            self.model = None
    
    def rerank(
        self, 
        query_doc_pairs: List[Tuple[str, str]], 
        batch_size: Optional[int] = None
    ) -> List[float]:
        """
        Rerank query-document pairs and return relevance scores.
        
        Args:
            query_doc_pairs: List of (query, document) tuples
            batch_size: Batch size for processing (optional)
        
        Returns:
            List of relevance scores (higher = more relevant)
        """
        if not self.model or not query_doc_pairs:
            return [0.0] * len(query_doc_pairs)
        
        start_time = time.time()
        
        try:
            batch_size = batch_size or self.batch_size
            
            # Prepare inputs - truncate documents if needed
            processed_pairs = []
            for query, doc in query_doc_pairs:
                # Truncate document to fit within max length
                # Reserve space for query and special tokens
                max_doc_length = self.max_length - len(query.split()) - 10
                
                if len(doc.split()) > max_doc_length:
                    doc_words = doc.split()[:max_doc_length]
                    doc = ' '.join(doc_words)
                
                processed_pairs.append([query, doc])
            
            # Get predictions in batches
            scores = self.model.predict(
                processed_pairs,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            
            # Convert to list of floats
            score_list = [float(score) for score in scores]
            
            # Record metrics
            duration = time.time() - start_time
            self.metrics.record_request_duration('reranking', duration)
            
            logger.debug(f"Reranked {len(query_doc_pairs)} pairs in {duration:.2f}s")
            return score_list
            
        except Exception as e:
            logger.error(f"Reranking failed: {str(e)}")
            return [0.0] * len(query_doc_pairs)
    
    def rerank_results(
        self, 
        query: str, 
        results: List[dict],
        content_field: str = 'content'
    ) -> List[dict]:
        """
        Rerank a list of search results.
        
        Args:
            query: Search query
            results: List of result dictionaries
            content_field: Field name containing document content
        
        Returns:
            Reranked list of results with updated scores
        """
        if not results or len(results) <= 1:
            return results
        
        try:
            # Prepare query-document pairs
            query_doc_pairs = []
            valid_results = []
            
            for result in results:
                content = result.get(content_field, '')
                if content:
                    query_doc_pairs.append((query, content))
                    valid_results.append(result)
            
            if not query_doc_pairs:
                return results
            
            # Get reranking scores
            rerank_scores = self.rerank(query_doc_pairs)
            
            # Update results with new scores
            reranked_results = []
            for i, result in enumerate(valid_results):
                if i < len(rerank_scores):
                    updated_result = result.copy()
                    updated_result['original_score'] = result.get('score', 0.0)
                    updated_result['rerank_score'] = rerank_scores[i]
                    updated_result['score'] = rerank_scores[i]  # Use rerank score as primary
                    reranked_results.append(updated_result)
            
            # Sort by rerank score
            reranked_results.sort(key=lambda x: x.get('rerank_score', 0.0), reverse=True)
            
            return reranked_results
            
        except Exception as e:
            logger.error(f"Result reranking failed: {str(e)}")
            return results
    
    def is_loaded(self) -> bool:
        """Check if the reranker model is loaded."""
        return self.model is not None
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'max_length': self.max_length,
            'device': self.device,
            'loaded': self.is_loaded(),
            'batch_size': self.batch_size
        }
    
    def predict_single(self, query: str, document: str) -> float:
        """
        Get relevance score for a single query-document pair.
        
        Args:
            query: Search query
            document: Document content
        
        Returns:
            Relevance score
        """
        if not self.model:
            return 0.0
        
        try:
            score = self.rerank([(query, document)])[0]
            return score
        except Exception as e:
            logger.error(f"Single prediction failed: {str(e)}")
            return 0.0
    
    def compare_documents(
        self, 
        query: str, 
        doc1: str, 
        doc2: str
    ) -> dict:
        """
        Compare two documents against a query and return detailed comparison.
        
        Args:
            query: Search query
            doc1: First document
            doc2: Second document
        
        Returns:
            Dictionary with comparison results
        """
        try:
            scores = self.rerank([(query, doc1), (query, doc2)])
            
            return {
                'document1_score': scores[0],
                'document2_score': scores[1],
                'winner': 'document1' if scores[0] > scores[1] else 'document2',
                'confidence': abs(scores[0] - scores[1]),
                'query': query
            }
            
        except Exception as e:
            logger.error(f"Document comparison failed: {str(e)}")
            return {
                'document1_score': 0.0,
                'document2_score': 0.0,
                'winner': 'tie',
                'confidence': 0.0,
                'error': str(e)
            }
    
    def batch_rerank_multiple_queries(
        self,
        queries: List[str],
        documents: List[str]
    ) -> List[List[float]]:
        """
        Rerank multiple queries against multiple documents.
        
        Args:
            queries: List of search queries
            documents: List of document contents
        
        Returns:
            Matrix of scores [query_idx][doc_idx] = score
        """
        if not queries or not documents:
            return []
        
        try:
            # Create all query-document pairs
            all_pairs = []
            for query in queries:
                for doc in documents:
                    all_pairs.append((query, doc))
            
            # Get all scores
            all_scores = self.rerank(all_pairs)
            
            # Reshape into matrix
            score_matrix = []
            for i in range(len(queries)):
                start_idx = i * len(documents)
                end_idx = start_idx + len(documents)
                query_scores = all_scores[start_idx:end_idx]
                score_matrix.append(query_scores)
            
            return score_matrix
            
        except Exception as e:
            logger.error(f"Batch multi-query reranking failed: {str(e)}")
            return [[0.0] * len(documents) for _ in queries]
    
    def get_top_passages(
        self,
        query: str,
        passages: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Get top-k most relevant passages for a query.
        
        Args:
            query: Search query
            passages: List of passage texts
            top_k: Number of top passages to return
        
        Returns:
            List of (passage, score) tuples sorted by relevance
        """
        if not passages:
            return []
        
        try:
            # Get scores for all passages
            query_doc_pairs = [(query, passage) for passage in passages]
            scores = self.rerank(query_doc_pairs)
            
            # Combine passages with scores
            passage_scores = list(zip(passages, scores))
            
            # Sort by score and take top-k
            passage_scores.sort(key=lambda x: x[1], reverse=True)
            
            return passage_scores[:top_k]
            
        except Exception as e:
            logger.error(f"Top passages selection failed: {str(e)}")
            return [(passage, 0.0) for passage in passages[:top_k]]
    
    def explain_relevance(
        self,
        query: str,
        document: str,
        threshold: float = 0.5
    ) -> dict:
        """
        Provide explanation of relevance score.
        
        Args:
            query: Search query
            document: Document content
            threshold: Threshold for relevance classification
        
        Returns:
            Dictionary with relevance explanation
        """
        try:
            score = self.predict_single(query, document)
            
            explanation = {
                'query': query,
                'document_preview': document[:200] + '...' if len(document) > 200 else document,
                'relevance_score': score,
                'threshold': threshold,
                'is_relevant': score >= threshold,
                'confidence_level': self._get_confidence_level(score),
                'interpretation': self._interpret_score(score)
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Relevance explanation failed: {str(e)}")
            return {
                'error': str(e),
                'relevance_score': 0.0,
                'is_relevant': False
            }
    
    def _get_confidence_level(self, score: float) -> str:
        """Get confidence level based on score magnitude."""
        abs_score = abs(score)
        
        if abs_score >= 2.0:
            return 'very_high'
        elif abs_score >= 1.0:
            return 'high'
        elif abs_score >= 0.5:
            return 'medium'
        elif abs_score >= 0.2:
            return 'low'
        else:
            return 'very_low'
    
    def _interpret_score(self, score: float) -> str:
        """Provide human-readable interpretation of the score."""
        if score >= 1.5:
            return 'Highly relevant - strong semantic match'
        elif score >= 0.5:
            return 'Relevant - good semantic match'
        elif score >= -0.5:
            return 'Somewhat relevant - partial match'
        elif score >= -1.5:
            return 'Low relevance - weak match'
        else:
            return 'Not relevant - no clear connection'
    
    def warm_up(self):
        """Warm up the model with a dummy prediction."""
        if not self.model:
            return
        
        try:
            logger.debug("Warming up reranker model...")
            dummy_pairs = [("test query", "test document")]
            self.rerank(dummy_pairs)
            logger.debug("Reranker model warmed up")
        except Exception as e:
            logger.warning(f"Model warm-up failed: {str(e)}")
