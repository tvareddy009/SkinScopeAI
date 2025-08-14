"""
Configuration Service

Centralized configuration management for SkinScope AI.
Reads environment variables and provides typed configuration
with sensible defaults for all application components.
"""

import os
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

class Config:
    """
    Centralized configuration management with environment variable support.
    Provides typed access to all application settings with validation.
    """
    
    def __init__(self):
        self._config = {}
        self._load_config()
    
    def _load_config(self):
        """Load configuration from environment variables."""
        
        # OpenAI Configuration
        self._config.update({
            'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY', ''),
            'OPENAI_MODEL': os.getenv('OPENAI_MODEL', 'gpt-4o'),  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024. do not change this unless explicitly requested by the user
            'OPENAI_MAX_TOKENS': int(os.getenv('OPENAI_MAX_TOKENS', '4000')),
            'OPENAI_TEMPERATURE': float(os.getenv('OPENAI_TEMPERATURE', '0.1')),
        })
        
        # Application Configuration
        self._config.update({
            'SESSION_SECRET': os.getenv('SESSION_SECRET', 'skinscope-dev-secret'),
            'FLASK_ENV': os.getenv('FLASK_ENV', 'development'),
            'PORT': int(os.getenv('PORT', '5000')),
            'DEBUG': os.getenv('FLASK_ENV', 'development') == 'development',
        })
        
        # OCR Configuration
        self._config.update({
            'OCR_LANGUAGES': os.getenv('OCR_LANGUAGES', 'en').split(','),
            'OCR_GPU': os.getenv('OCR_GPU', 'false').lower() == 'true',
            'OCR_CONFIDENCE_THRESHOLD': float(os.getenv('OCR_CONFIDENCE_THRESHOLD', '0.6')),
        })
        
        # Retrieval Configuration
        self._config.update({
            'EMBEDDING_MODEL': os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2'),
            'RERANKER_MODEL': os.getenv('RERANKER_MODEL', 'cross-encoder/ms-marco-MiniLM-L-6-v2'),
            'FAISS_INDEX_TYPE': os.getenv('FAISS_INDEX_TYPE', 'HNSW'),
            'MAX_RETRIEVAL_RESULTS': int(os.getenv('MAX_RETRIEVAL_RESULTS', '20')),
            'BM25_K1': float(os.getenv('BM25_K1', '1.2')),
            'BM25_B': float(os.getenv('BM25_B', '0.75')),
        })
        
        # Agentic Configuration
        self._config.update({
            'MAX_ITERATIONS': int(os.getenv('MAX_ITERATIONS', '3')),
            'CRITIC_THRESHOLD': float(os.getenv('CRITIC_THRESHOLD', '0.7')),
            'ENABLE_REWRITING': os.getenv('ENABLE_REWRITING', 'true').lower() == 'true',
            'ENABLE_STREAMING': os.getenv('ENABLE_STREAMING', 'true').lower() == 'true',
        })
        
        # Storage Configuration
        self._config.update({
            'UPLOAD_FOLDER': os.getenv('UPLOAD_FOLDER', 'uploads'),
            'RESEARCH_PAPERS_FOLDER': os.getenv('RESEARCH_PAPERS_FOLDER', 'research_papers'),
            'FAISS_INDEX_FOLDER': os.getenv('FAISS_INDEX_FOLDER', 'faiss_index'),
            'DATA_FOLDER': os.getenv('DATA_FOLDER', 'data'),
            'MAX_FILE_SIZE': int(os.getenv('MAX_FILE_SIZE', '16777216')),  # 16MB
        })
        
        # Metrics Configuration
        self._config.update({
            'ENABLE_METRICS': os.getenv('ENABLE_METRICS', 'true').lower() == 'true',
            'METRICS_PORT': int(os.getenv('METRICS_PORT', '9090')),
        })
        
        # Logging Configuration
        self._config.update({
            'LOG_LEVEL': os.getenv('LOG_LEVEL', 'INFO'),
            'LOG_FORMAT': os.getenv('LOG_FORMAT', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        })
        
        # Validate critical configuration
        self._validate_config()
    
    def _validate_config(self):
        """Validate critical configuration values."""
        
        # Check OpenAI API key
        if not self._config['OPENAI_API_KEY']:
            logger.warning("OPENAI_API_KEY not set - AI features will not work")
        
        # Validate model parameters
        if self._config['OPENAI_TEMPERATURE'] < 0 or self._config['OPENAI_TEMPERATURE'] > 2:
            logger.warning(f"Invalid OPENAI_TEMPERATURE: {self._config['OPENAI_TEMPERATURE']}")
            self._config['OPENAI_TEMPERATURE'] = 0.1
        
        # Validate iteration limits
        if self._config['MAX_ITERATIONS'] < 1 or self._config['MAX_ITERATIONS'] > 10:
            logger.warning(f"Invalid MAX_ITERATIONS: {self._config['MAX_ITERATIONS']}")
            self._config['MAX_ITERATIONS'] = 3
        
        # Validate threshold
        if self._config['CRITIC_THRESHOLD'] < 0 or self._config['CRITIC_THRESHOLD'] > 1:
            logger.warning(f"Invalid CRITIC_THRESHOLD: {self._config['CRITIC_THRESHOLD']}")
            self._config['CRITIC_THRESHOLD'] = 0.7
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key
            default: Default value if key not found
        
        Returns:
            Configuration value or default
        """
        return self._config.get(key, default)
    
    def get_openai_config(self) -> Dict[str, Any]:
        """Get OpenAI-specific configuration."""
        return {
            'api_key': self._config['OPENAI_API_KEY'],
            'model': self._config['OPENAI_MODEL'],
            'max_tokens': self._config['OPENAI_MAX_TOKENS'],
            'temperature': self._config['OPENAI_TEMPERATURE'],
        }
    
    def get_retrieval_config(self) -> Dict[str, Any]:
        """Get retrieval-specific configuration."""
        return {
            'embedding_model': self._config['EMBEDDING_MODEL'],
            'reranker_model': self._config['RERANKER_MODEL'],
            'faiss_index_type': self._config['FAISS_INDEX_TYPE'],
            'max_results': self._config['MAX_RETRIEVAL_RESULTS'],
            'bm25_k1': self._config['BM25_K1'],
            'bm25_b': self._config['BM25_B'],
        }
    
    def get_agentic_config(self) -> Dict[str, Any]:
        """Get agentic workflow configuration."""
        return {
            'max_iterations': self._config['MAX_ITERATIONS'],
            'critic_threshold': self._config['CRITIC_THRESHOLD'],
            'enable_rewriting': self._config['ENABLE_REWRITING'],
            'enable_streaming': self._config['ENABLE_STREAMING'],
        }
    
    def get_storage_config(self) -> Dict[str, Any]:
        """Get storage-related configuration."""
        return {
            'upload_folder': self._config['UPLOAD_FOLDER'],
            'research_papers_folder': self._config['RESEARCH_PAPERS_FOLDER'],
            'faiss_index_folder': self._config['FAISS_INDEX_FOLDER'],
            'data_folder': self._config['DATA_FOLDER'],
            'max_file_size': self._config['MAX_FILE_SIZE'],
        }
    
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self._config['FLASK_ENV'] == 'development'
    
    def is_debug(self) -> bool:
        """Check if debug mode is enabled."""
        return self._config['DEBUG']
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access."""
        return self._config[key]
    
    def __contains__(self, key: str) -> bool:
        """Allow 'in' operator usage."""
        return key in self._config
    
    def update(self, updates: Dict[str, Any]):
        """Update configuration with new values."""
        self._config.update(updates)
        self._validate_config()
