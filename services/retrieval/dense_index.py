"""
Dense Index

Vector-based retrieval using sentence transformers and FAISS
for semantic similarity search in scientific literature.
Optimized for finding conceptually related ingredient research.
"""

import logging
import os
import pickle
import json
import numpy as np
from typing import Dict, List, Any, Optional, Union
import faiss
from sentence_transformers import SentenceTransformer
from ..config import Config

logger = logging.getLogger(__name__)

class DenseIndex:
    """
    Dense vector retrieval index using sentence transformers and FAISS.
    Provides semantic similarity search for ingredient research literature.
    """
    
    def __init__(self):
        self.config = Config()
        self.index_folder = self.config.get('FAISS_INDEX_FOLDER', 'faiss_index')
        
        # File paths
        self.faiss_file = os.path.join(self.index_folder, 'dense_index.faiss')
        self.documents_file = os.path.join(self.index_folder, 'dense_documents.json')
        self.metadata_file = os.path.join(self.index_folder, 'dense_metadata.pkl')
        
        # Configuration
        self.model_name = self.config.get('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
        self.index_type = self.config.get('FAISS_INDEX_TYPE', 'HNSW')
        
        # Components
        self.encoder = None
        self.faiss_index = None
        self.documents = []
        self.embeddings = None
        
        # Index parameters
        self.dimension = 384  # Default for all-MiniLM-L6-v2
        
        # Initialize model
        self._initialize_encoder()
        
        # Ensure directory exists
        os.makedirs(self.index_folder, exist_ok=True)
    
    def _initialize_encoder(self):
        """Initialize sentence transformer model."""
        try:
            logger.info(f"Loading sentence transformer: {self.model_name}")
            self.encoder = SentenceTransformer(self.model_name)
            
            # Get actual embedding dimension
            test_embedding = self.encoder.encode(["test"])
            self.dimension = test_embedding.shape[1]
            
            logger.info(f"Sentence transformer loaded, embedding dimension: {self.dimension}")
            
        except Exception as e:
            logger.error(f"Failed to load sentence transformer: {str(e)}")
            self.encoder = None
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Add documents to the dense index.
        
        Args:
            documents: List of document dictionaries
        
        Returns:
            Boolean indicating success
        """
        if not self.encoder:
            logger.error("Encoder not initialized")
            return False
        
        try:
            logger.info(f"Adding {len(documents)} documents to dense index")
            
            # Prepare documents and texts for encoding
            new_documents = []
            texts_to_encode = []
            
            for doc in documents:
                if not isinstance(doc, dict):
                    continue
                
                # Extract content
                content = doc.get('content', doc.get('text', ''))
                if not content:
                    continue
                
                doc_id = doc.get('id', f"doc_{len(new_documents)}")
                title = doc.get('title', '')
                
                # Create document entry
                doc_entry = {
                    'id': doc_id,
                    'title': title,
                    'content': content,
                    'metadata': doc.get('metadata', {})
                }
                
                new_documents.append(doc_entry)
                
                # Combine title and content for embedding
                combined_text = f"{title} {content}" if title else content
                texts_to_encode.append(combined_text)
            
            if not new_documents:
                logger.warning("No valid documents to add to dense index")
                return False
            
            # Generate embeddings
            logger.info("Generating embeddings...")
            new_embeddings = self.encoder.encode(
                texts_to_encode,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            
            # Add to existing data
            self.documents.extend(new_documents)
            
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])
            
            # Rebuild FAISS index
            self._build_faiss_index()
            
            logger.info(f"Dense index updated with {len(new_documents)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add documents to dense index: {str(e)}")
            return False
    
    def _build_faiss_index(self):
        """Build or rebuild the FAISS index."""
        if self.embeddings is None or len(self.embeddings) == 0:
            logger.warning("No embeddings available for FAISS index")
            return
        
        try:
            # Normalize embeddings
            embeddings_norm = self.embeddings / np.linalg.norm(
                self.embeddings, axis=1, keepdims=True
            )
            
            # Create appropriate FAISS index
            if self.index_type.upper() == 'HNSW':
                # HNSW index for better recall
                self.faiss_index = faiss.IndexHNSWFlat(self.dimension, 32)
                self.faiss_index.hnsw.efConstruction = 40
            elif self.index_type.upper() == 'IVF':
                # IVF index for larger datasets
                nlist = min(100, max(1, len(self.embeddings) // 20))
                quantizer = faiss.IndexFlatIP(self.dimension)
                self.faiss_index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
                self.faiss_index.train(embeddings_norm.astype(np.float32))
            else:
                # Simple flat index (exact search)
                self.faiss_index = faiss.IndexFlatIP(self.dimension)
            
            # Add embeddings to index
            self.faiss_index.add(embeddings_norm.astype(np.float32))
            
            logger.info(f"FAISS index built with {len(self.embeddings)} embeddings")
            
        except Exception as e:
            logger.error(f"Failed to build FAISS index: {str(e)}")
            self.faiss_index = None
    
    def search(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """
        Search the dense index.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
        
        Returns:
            List of search results with similarity scores
        """
        if not self.encoder or not self.faiss_index or not query.strip():
            return []
        
        try:
            # Encode query
            query_embedding = self.encoder.encode([query])
            query_norm = query_embedding / np.linalg.norm(query_embedding)
            
            # Search FAISS index
            scores, indices = self.faiss_index.search(
                query_norm.astype(np.float32), 
                max_results
            )
            
            # Build results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx >= 0 and idx < len(self.documents):  # Valid index
                    doc = self.documents[idx]
                    result = {
                        'id': doc['id'],
                        'title': doc['title'],
                        'content': doc['content'],
                        'score': float(score),
                        'metadata': doc.get('metadata', {}),
                        'search_type': 'dense'
                    }
                    results.append(result)
            
            logger.debug(f"Dense search returned {len(results)} results for query: {query[:50]}...")
            return results
            
        except Exception as e:
            logger.error(f"Dense search failed: {str(e)}")
            return []
    
    def save_index(self) -> bool:
        """Save dense index to disk."""
        try:
            # Save FAISS index
            if self.faiss_index:
                faiss.write_index(self.faiss_index, self.faiss_file)
            
            # Save documents
            with open(self.documents_file, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, indent=2, ensure_ascii=False)
            
            # Save metadata and embeddings
            metadata = {
                'model_name': self.model_name,
                'dimension': self.dimension,
                'index_type': self.index_type,
                'embeddings': self.embeddings.tolist() if self.embeddings is not None else None
            }
            
            with open(self.metadata_file, 'wb') as f:
                pickle.dump(metadata, f)
            
            logger.info(f"Dense index saved with {len(self.documents)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save dense index: {str(e)}")
            return False
    
    def load_index(self) -> bool:
        """Load dense index from disk."""
        try:
            if not all(os.path.exists(f) for f in [self.faiss_file, self.documents_file, self.metadata_file]):
                logger.info("Dense index files not found")
                return False
            
            # Load metadata
            with open(self.metadata_file, 'rb') as f:
                metadata = pickle.load(f)
            
            self.model_name = metadata.get('model_name', self.model_name)
            self.dimension = metadata.get('dimension', self.dimension)
            self.index_type = metadata.get('index_type', self.index_type)
            
            # Load embeddings
            embeddings_list = metadata.get('embeddings')
            if embeddings_list:
                self.embeddings = np.array(embeddings_list)
            
            # Load documents
            with open(self.documents_file, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
            
            # Load FAISS index
            self.faiss_index = faiss.read_index(self.faiss_file)
            
            logger.info(f"Dense index loaded with {len(self.documents)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load dense index: {str(e)}")
            return False
    
    def clear(self):
        """Clear the dense index."""
        self.faiss_index = None
        self.documents = []
        self.embeddings = None
    
    def get_document_count(self) -> int:
        """Get number of documents in the index."""
        return len(self.documents)
    
    def get_document_ids(self) -> List[str]:
        """Get list of document IDs in the index."""
        return [doc['id'] for doc in self.documents]
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get document by ID."""
        for doc in self.documents:
            if doc['id'] == doc_id:
                return doc
        return None
    
    def get_similar_documents(self, doc_id: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Find documents similar to a given document."""
        doc = self.get_document_by_id(doc_id)
        if not doc:
            return []
        
        # Use document content as query
        content = f"{doc['title']} {doc['content']}"
        results = self.search(content, max_results + 1)  # +1 to account for self-match
        
        # Remove the original document from results
        return [r for r in results if r['id'] != doc_id][:max_results]
    
    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        """Get embedding for a text string."""
        if not self.encoder:
            return None
        
        try:
            return self.encoder.encode([text])[0]
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            return None
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts."""
        emb1 = self.get_embedding(text1)
        emb2 = self.get_embedding(text2)
        
        if emb1 is None or emb2 is None:
            return 0.0
        
        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)
    
    def get_index_info(self) -> Dict[str, Any]:
        """Get information about the index."""
        return {
            'document_count': len(self.documents),
            'embedding_dimension': self.dimension,
            'model_name': self.model_name,
            'index_type': self.index_type,
            'faiss_index_loaded': self.faiss_index is not None,
            'encoder_loaded': self.encoder is not None,
            'embeddings_shape': self.embeddings.shape if self.embeddings is not None else None
        }
    
    def rebuild_embeddings(self) -> bool:
        """Regenerate embeddings for all documents."""
        if not self.encoder or not self.documents:
            return False
        
        try:
            logger.info("Regenerating embeddings for all documents...")
            
            # Prepare texts
            texts = []
            for doc in self.documents:
                title = doc.get('title', '')
                content = doc.get('content', '')
                combined = f"{title} {content}" if title else content
                texts.append(combined)
            
            # Generate embeddings
            self.embeddings = self.encoder.encode(
                texts,
                batch_size=32,
                show_progress_bar=True,
                convert_to_numpy=True
            )
            
            # Rebuild FAISS index
            self._build_faiss_index()
            
            logger.info("Embeddings regenerated successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to rebuild embeddings: {str(e)}")
            return False
    
    def update_encoder(self, model_name: str) -> bool:
        """Update the encoder model and regenerate embeddings."""
        try:
            logger.info(f"Updating encoder to: {model_name}")
            
            # Load new model
            new_encoder = SentenceTransformer(model_name)
            
            # Get new dimension
            test_embedding = new_encoder.encode(["test"])
            new_dimension = test_embedding.shape[1]
            
            # Update instance variables
            self.encoder = new_encoder
            self.model_name = model_name
            self.dimension = new_dimension
            
            # Regenerate embeddings if we have documents
            if self.documents:
                return self.rebuild_embeddings()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to update encoder: {str(e)}")
            return False
