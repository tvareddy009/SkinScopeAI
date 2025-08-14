"""
PDF Service

Handles PDF upload, processing, and indexing for research papers.
Extracts text content and integrates with the retrieval system
for evidence-based ingredient analysis.
"""

import logging
import os
import time
from typing import Dict, List, Any, Optional
import PyPDF2
import pymupdf  # fitz
from .config import Config
from .metrics import MetricsService

logger = logging.getLogger(__name__)

class PDFService:
    """
    Service for processing PDF research papers and integrating with search indices.
    Handles text extraction, metadata parsing, and index updates.
    """
    
    def __init__(self):
        self.config = Config()
        self.metrics = MetricsService()
        self.research_folder = self.config.get('RESEARCH_PAPERS_FOLDER', 'research_papers')
        
        # Ensure research folder exists
        os.makedirs(self.research_folder, exist_ok=True)
    
    def extract_text(self, pdf_path: str) -> str:
        """
        Extract text from PDF using multiple methods for reliability.
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Extracted text string
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        start_time = time.time()
        
        try:
            # Try PyMuPDF first (generally more reliable)
            text = self._extract_with_pymupdf(pdf_path)
            
            # Fallback to PyPDF2 if PyMuPDF fails or returns insufficient text
            if not text or len(text) < 100:
                logger.info("Falling back to PyPDF2 for text extraction")
                text = self._extract_with_pypdf2(pdf_path)
            
            # Record metrics
            duration = time.time() - start_time
            self.metrics.record_request_duration('pdf_extraction', duration)
            self.metrics.increment_request_counter('pdf_extraction', 'success')
            
            logger.info(f"PDF extraction completed: {len(text)} characters from {pdf_path}")
            return text
            
        except Exception as e:
            self.metrics.increment_request_counter('pdf_extraction', 'error')
            logger.error(f"PDF extraction failed for {pdf_path}: {str(e)}")
            raise Exception(f"Failed to extract text from PDF: {str(e)}")
    
    def _extract_with_pymupdf(self, pdf_path: str) -> str:
        """Extract text using PyMuPDF (fitz)."""
        try:
            doc = pymupdf.open(pdf_path)
            text_blocks = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                if text.strip():
                    text_blocks.append(text)
            
            doc.close()
            return "\n".join(text_blocks)
            
        except Exception as e:
            logger.warning(f"PyMuPDF extraction failed: {str(e)}")
            return ""
    
    def _extract_with_pypdf2(self, pdf_path: str) -> str:
        """Extract text using PyPDF2 as fallback."""
        try:
            text_blocks = []
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text.strip():
                        text_blocks.append(text)
            
            return "\n".join(text_blocks)
            
        except Exception as e:
            logger.warning(f"PyPDF2 extraction failed: {str(e)}")
            return ""
    
    def extract_metadata(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract metadata from PDF.
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Dictionary with metadata information
        """
        metadata = {
            'title': '',
            'author': '',
            'subject': '',
            'creator': '',
            'producer': '',
            'creation_date': '',
            'modification_date': '',
            'page_count': 0,
            'file_size': 0
        }
        
        try:
            # File size
            metadata['file_size'] = os.path.getsize(pdf_path)
            
            # Try PyMuPDF for metadata
            try:
                doc = pymupdf.open(pdf_path)
                pdf_metadata = doc.metadata
                metadata['page_count'] = len(doc)
                
                if pdf_metadata:
                    metadata.update({
                        'title': pdf_metadata.get('title', ''),
                        'author': pdf_metadata.get('author', ''),
                        'subject': pdf_metadata.get('subject', ''),
                        'creator': pdf_metadata.get('creator', ''),
                        'producer': pdf_metadata.get('producer', ''),
                        'creation_date': str(pdf_metadata.get('creationDate', '')),
                        'modification_date': str(pdf_metadata.get('modDate', ''))
                    })
                
                doc.close()
                
            except Exception:
                # Fallback to PyPDF2
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    metadata['page_count'] = len(pdf_reader.pages)
                    
                    if pdf_reader.metadata:
                        metadata.update({
                            'title': pdf_reader.metadata.get('/Title', ''),
                            'author': pdf_reader.metadata.get('/Author', ''),
                            'subject': pdf_reader.metadata.get('/Subject', ''),
                            'creator': pdf_reader.metadata.get('/Creator', ''),
                            'producer': pdf_reader.metadata.get('/Producer', ''),
                        })
            
        except Exception as e:
            logger.warning(f"Metadata extraction failed for {pdf_path}: {str(e)}")
        
        return metadata
    
    def process_and_index(self, pdf_path: str) -> bool:
        """
        Process PDF and add to search indices.
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Boolean indicating success
        """
        try:
            # Extract text and metadata
            text = self.extract_text(pdf_path)
            metadata = self.extract_metadata(pdf_path)
            
            if not text or len(text) < 50:
                logger.warning(f"Insufficient text extracted from {pdf_path}")
                return False
            
            # Prepare document for indexing
            document = {
                'id': os.path.basename(pdf_path),
                'title': metadata.get('title', os.path.basename(pdf_path)),
                'content': text,
                'author': metadata.get('author', ''),
                'file_path': pdf_path,
                'page_count': metadata.get('page_count', 0),
                'file_size': metadata.get('file_size', 0),
                'processed_date': time.time()
            }
            
            # Add to indices (this will be handled by the build_index script)
            # For now, we'll save the processed data
            self._save_processed_document(document)
            
            logger.info(f"PDF processed successfully: {pdf_path}")
            return True
            
        except Exception as e:
            logger.error(f"PDF processing failed for {pdf_path}: {str(e)}")
            return False
    
    def _save_processed_document(self, document: Dict[str, Any]):
        """Save processed document data for indexing."""
        try:
            import json
            
            processed_folder = os.path.join(self.research_folder, 'processed')
            os.makedirs(processed_folder, exist_ok=True)
            
            doc_file = os.path.join(processed_folder, f"{document['id']}.json")
            
            with open(doc_file, 'w', encoding='utf-8') as f:
                json.dump(document, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            logger.error(f"Failed to save processed document: {str(e)}")
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks for indexing.
        
        Args:
            text: Text to chunk
            chunk_size: Target chunk size in characters
            overlap: Overlap size between chunks
        
        Returns:
            List of chunk dictionaries
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Find a good break point (sentence boundary)
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                sentence_ends = ['. ', '! ', '? ', '\n\n']
                best_break = -1
                
                for i in range(max(0, end - 100), end):
                    for ending in sentence_ends:
                        if text[i:i+len(ending)] == ending:
                            best_break = i + len(ending)
                
                if best_break > start:
                    end = best_break
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    'id': chunk_id,
                    'text': chunk_text,
                    'start': start,
                    'end': end,
                    'length': len(chunk_text)
                })
                chunk_id += 1
            
            # Move start position with overlap
            start = max(start + 1, end - overlap)
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        return chunks
    
    def get_processed_documents(self) -> List[Dict[str, Any]]:
        """
        Get list of processed documents.
        
        Returns:
            List of processed document metadata
        """
        documents = []
        processed_folder = os.path.join(self.research_folder, 'processed')
        
        if not os.path.exists(processed_folder):
            return documents
        
        try:
            import json
            
            for filename in os.listdir(processed_folder):
                if filename.endswith('.json'):
                    file_path = os.path.join(processed_folder, filename)
                    
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            document = json.load(f)
                            documents.append(document)
                    except Exception as e:
                        logger.warning(f"Failed to load processed document {filename}: {str(e)}")
                        
        except Exception as e:
            logger.error(f"Failed to get processed documents: {str(e)}")
        
        return documents
    
    def validate_pdf(self, pdf_path: str) -> bool:
        """
        Validate that file is a readable PDF.
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Boolean indicating if PDF is valid
        """
        try:
            # Check file exists and has PDF extension
            if not os.path.exists(pdf_path):
                return False
            
            if not pdf_path.lower().endswith('.pdf'):
                return False
            
            # Try to open with PyMuPDF
            doc = pymupdf.open(pdf_path)
            page_count = len(doc)
            doc.close()
            
            return page_count > 0
            
        except Exception:
            # Try PyPDF2 as fallback
            try:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    return len(pdf_reader.pages) > 0
            except Exception:
                return False
    
    def get_pdf_info(self, pdf_path: str) -> Dict[str, Any]:
        """
        Get basic information about a PDF file.
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Dictionary with PDF information
        """
        info = {
            'valid': False,
            'page_count': 0,
            'file_size': 0,
            'title': '',
            'has_text': False,
            'estimated_text_length': 0
        }
        
        try:
            if not self.validate_pdf(pdf_path):
                return info
            
            info['valid'] = True
            info['file_size'] = os.path.getsize(pdf_path)
            
            # Quick metadata check
            metadata = self.extract_metadata(pdf_path)
            info['page_count'] = metadata['page_count']
            info['title'] = metadata['title'] or os.path.basename(pdf_path)
            
            # Quick text check (first page only)
            try:
                doc = pymupdf.open(pdf_path)
                if len(doc) > 0:
                    first_page_text = doc.load_page(0).get_text()
                    info['has_text'] = len(first_page_text.strip()) > 50
                    info['estimated_text_length'] = len(first_page_text) * info['page_count']
                doc.close()
            except Exception:
                pass
                
        except Exception as e:
            logger.warning(f"Failed to get PDF info for {pdf_path}: {str(e)}")
        
        return info
