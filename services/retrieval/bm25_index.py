"""
BM25 Index

Sparse retrieval using BM25 algorithm for exact term matching
in scientific literature. Optimized for ingredient and research
paper search with custom tokenization and scoring.
"""

import logging
import os
import pickle
import json
from typing import Dict, List, Any, Optional
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
import re
from ..config import Config

logger = logging.getLogger(__name__)

class BM25Index:
    """
    BM25-based sparse retrieval index for exact term matching.
    Handles tokenization, stemming, and relevance scoring for
    scientific literature search.
    """
    
    def __init__(self):
        self.config = Config()
        self.index_folder = self.config.get('FAISS_INDEX_FOLDER', 'faiss_index')
        self.bm25_file = os.path.join(self.index_folder, 'bm25_index.pkl')
        self.documents_file = os.path.join(self.index_folder, 'bm25_documents.json')
        
        # BM25 parameters
        self.k1 = self.config.get('BM25_K1', 1.2)
        self.b = self.config.get('BM25_B', 0.75)
        
        # Index components
        self.bm25 = None
        self.documents = []
        self.tokenized_corpus = []
        
        # NLP components
        self.stemmer = PorterStemmer()
        self.stopwords = set()
        
        # Initialize NLP resources
        self._initialize_nltk()
        
        # Ensure index directory exists
        os.makedirs(self.index_folder, exist_ok=True)
    
    def _initialize_nltk(self):
        """Initialize NLTK resources with error handling."""
        try:
            # Download required NLTK data
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            
            # Load stopwords
            self.stopwords = set(stopwords.words('english'))
            
            # Add custom stopwords for ingredient analysis
            custom_stopwords = {
                'ingredient', 'ingredients', 'contains', 'may', 'include',
                'product', 'cosmetic', 'skincare', 'formula', 'formulation'
            }
            self.stopwords.update(custom_stopwords)
            
            logger.debug("NLTK resources initialized")
            
        except Exception as e:
            logger.warning(f"NLTK initialization failed: {str(e)}")
            # Fallback to basic tokenization
            self.stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    
    def tokenize_text(self, text: str) -> List[str]:
        """
        Tokenize and preprocess text for BM25 indexing.
        
        Args:
            text: Input text to tokenize
        
        Returns:
            List of processed tokens
        """
        if not text:
            return []
        
        try:
            # Convert to lowercase
            text = text.lower()
            
            # Remove special characters but keep chemical notation
            text = re.sub(r'[^\w\s\-\(\)\[\]]', ' ', text)
            
            # Tokenize
            try:
                tokens = word_tokenize(text)
            except Exception:
                # Fallback to simple split
                tokens = text.split()
            
            # Process tokens
            processed_tokens = []
            for token in tokens:
                # Skip very short tokens and numbers
                if len(token) < 2 or token.isdigit():
                    continue
                
                # Skip stopwords
                if token in self.stopwords:
                    continue
                
                # Skip pure punctuation
                if all(c in string.punctuation for c in token):
                    continue
                
                # Apply stemming
                try:
                    stemmed = self.stemmer.stem(token)
                    processed_tokens.append(stemmed)
                except Exception:
                    processed_tokens.append(token)
            
            return processed_tokens
            
        except Exception as e:
            logger.error(f"Tokenization failed: {str(e)}")
            return text.lower().split()
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Add documents to the BM25 index.
        
        Args:
            documents: List of document dictionaries with 'id', 'content', etc.
        
        Returns:
            Boolean indicating success
        """
        try:
            logger.info(f"Adding {len(documents)} documents to BM25 index")
            
            # Process documents
            new_documents = []
            new_tokenized = []
            
            for doc in documents:
                if not isinstance(doc, dict):
                    continue
                
                # Extract content
                content = doc.get('content', doc.get('text', ''))
                if not content:
                    continue
                
                # Ensure required fields
                doc_id = doc.get('id', f"doc_{len(new_documents)}")
                title = doc.get('title', '')
                
                # Create document entry
                doc_entry = {
                    'id': doc_id,
                    'title': title,
                    'content': content,
                    'metadata': doc.get('metadata', {})
                }
                
                # Tokenize content
                tokens = self.tokenize_text(f"{title} {content}")
                if tokens:
                    new_documents.append(doc_entry)
                    new_tokenized.append(tokens)
            
            if not new_documents:
                logger.warning("No valid documents to add to BM25 index")
                return False
            
            # Update index
            self.documents.extend(new_documents)
            self.tokenized_corpus.extend(new_tokenized)
            
            # Rebuild BM25 index
            self.bm25 = BM25Okapi(
                self.tokenized_corpus,
                k1=self.k1,
                b=self.b
            )
            
            logger.info(f"BM25 index updated with {len(new_documents)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add documents to BM25 index: {str(e)}")
            return False
    
    def search(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """
        Search the BM25 index.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
        
        Returns:
            List of search results with scores
        """
        if not self.bm25 or not query.strip():
            return []
        
        try:
            # Tokenize query
            query_tokens = self.tokenize_text(query)
            if not query_tokens:
                return []
            
            # Get BM25 scores
            scores = self.bm25.get_scores(query_tokens)
            
            # Get top results
            top_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:max_results]
            
            # Build results
            results = []
            for idx in top_indices:
                if scores[idx] > 0:  # Only include positive scores
                    doc = self.documents[idx]
                    result = {
                        'id': doc['id'],
                        'title': doc['title'],
                        'content': doc['content'],
                        'score': float(scores[idx]),
                        'metadata': doc.get('metadata', {}),
                        'search_type': 'bm25'
                    }
                    results.append(result)
            
            logger.debug(f"BM25 search returned {len(results)} results for query: {query[:50]}...")
            return results
            
        except Exception as e:
            logger.error(f"BM25 search failed: {str(e)}")
            return []
    
    def save_index(self) -> bool:
        """Save BM25 index to disk."""
        try:
            # Save BM25 object
            with open(self.bm25_file, 'wb') as f:
                pickle.dump({
                    'bm25': self.bm25,
                    'tokenized_corpus': self.tokenized_corpus
                }, f)
            
            # Save documents
            with open(self.documents_file, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, indent=2, ensure_ascii=False)
            
            logger.info(f"BM25 index saved with {len(self.documents)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save BM25 index: {str(e)}")
            return False
    
    def load_index(self) -> bool:
        """Load BM25 index from disk."""
        try:
            if not os.path.exists(self.bm25_file) or not os.path.exists(self.documents_file):
                logger.info("BM25 index files not found")
                return False
            
            # Load BM25 object
            with open(self.bm25_file, 'rb') as f:
                data = pickle.load(f)
                self.bm25 = data['bm25']
                self.tokenized_corpus = data['tokenized_corpus']
            
            # Load documents
            with open(self.documents_file, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
            
            logger.info(f"BM25 index loaded with {len(self.documents)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load BM25 index: {str(e)}")
            return False
    
    def clear(self):
        """Clear the BM25 index."""
        self.bm25 = None
        self.documents = []
        self.tokenized_corpus = []
    
    def get_document_ids(self) -> List[str]:
        """Get list of document IDs in the index."""
        return [doc['id'] for doc in self.documents]
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get document by ID."""
        for doc in self.documents:
            if doc['id'] == doc_id:
                return doc
        return None
    
    def get_index_info(self) -> Dict[str, Any]:
        """Get information about the index."""
        return {
            'document_count': len(self.documents),
            'average_doc_length': self._get_average_doc_length(),
            'vocabulary_size': len(set(token for tokens in self.tokenized_corpus for token in tokens)),
            'k1_parameter': self.k1,
            'b_parameter': self.b,
            'index_loaded': self.bm25 is not None
        }
    
    def _get_average_doc_length(self) -> float:
        """Calculate average document length in tokens."""
        if not self.tokenized_corpus:
            return 0.0
        
        total_tokens = sum(len(tokens) for tokens in self.tokenized_corpus)
        return total_tokens / len(self.tokenized_corpus)
    
    def update_parameters(self, k1: float = None, b: float = None):
        """Update BM25 parameters and rebuild index."""
        if k1 is not None:
            self.k1 = k1
        if b is not None:
            self.b = b
        
        # Rebuild index with new parameters
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(
                self.tokenized_corpus,
                k1=self.k1,
                b=self.b
            )
            logger.info(f"BM25 parameters updated: k1={self.k1}, b={self.b}")
    
    def get_term_frequencies(self, query: str) -> Dict[str, int]:
        """Get term frequencies for a query across the corpus."""
        if not self.tokenized_corpus:
            return {}
        
        query_tokens = self.tokenize_text(query)
        term_frequencies = {}
        
        for token in query_tokens:
            count = 0
            for doc_tokens in self.tokenized_corpus:
                if token in doc_tokens:
                    count += 1
            term_frequencies[token] = count
        
        return term_frequencies
    
    def explain_score(self, query: str, doc_id: str) -> Dict[str, Any]:
        """Explain BM25 score for a specific document."""
        if not self.bm25:
            return {}
        
        # Find document
        doc_idx = None
        for i, doc in enumerate(self.documents):
            if doc['id'] == doc_id:
                doc_idx = i
                break
        
        if doc_idx is None:
            return {'error': 'Document not found'}
        
        # Get query tokens
        query_tokens = self.tokenize_text(query)
        
        # Calculate score components (simplified explanation)
        doc_tokens = self.tokenized_corpus[doc_idx]
        doc_length = len(doc_tokens)
        avg_doc_length = self._get_average_doc_length()
        
        explanation = {
            'document_id': doc_id,
            'query_tokens': query_tokens,
            'document_length': doc_length,
            'average_document_length': avg_doc_length,
            'score_components': {}
        }
        
        for token in query_tokens:
            tf = doc_tokens.count(token)  # Term frequency in document
            df = sum(1 for tokens in self.tokenized_corpus if token in tokens)  # Document frequency
            
            explanation['score_components'][token] = {
                'term_frequency': tf,
                'document_frequency': df,
                'inverse_document_frequency': len(self.documents) / max(1, df)
            }
        
        return explanation
