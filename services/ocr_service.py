"""
OCR Service

EasyOCR integration for extracting text from skincare product images.
Handles image preprocessing, text extraction, and post-processing
with confidence scoring and language detection.
"""

import logging
import os
import time
import cv2
import numpy as np
from typing import Optional, Dict, Any, List
from PIL import Image, ImageEnhance
import easyocr
from .config import Config
from .metrics import MetricsService
from .schemas import OCRResult

logger = logging.getLogger(__name__)

class OCRService:
    """
    OCR service for extracting text from product images.
    Uses EasyOCR with preprocessing pipeline for optimal text recognition.
    """
    
    def __init__(self):
        self.config = Config()
        self.metrics = MetricsService()
        
        # OCR configuration
        self.languages = self.config.get('OCR_LANGUAGES', ['en'])
        self.gpu = self.config.get('OCR_GPU', False)
        self.confidence_threshold = self.config.get('OCR_CONFIDENCE_THRESHOLD', 0.6)
        
        # Initialize EasyOCR reader
        self.reader = None
        self._initialize_reader()
    
    def _initialize_reader(self):
        """Initialize EasyOCR reader with error handling."""
        try:
            logger.info(f"Initializing EasyOCR with languages: {self.languages}")
            self.reader = easyocr.Reader(
                self.languages,
                gpu=self.gpu,
                verbose=False
            )
            logger.info("EasyOCR initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {str(e)}")
            # Fallback to CPU mode if GPU fails
            if self.gpu:
                logger.info("Retrying with CPU mode...")
                try:
                    self.reader = easyocr.Reader(
                        self.languages,
                        gpu=False,
                        verbose=False
                    )
                    logger.info("EasyOCR initialized in CPU mode")
                except Exception as cpu_error:
                    logger.error(f"CPU fallback also failed: {str(cpu_error)}")
                    self.reader = None
    
    def extract_text(self, image_path: str) -> str:
        """
        Extract text from image file.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Extracted text string
        """
        if not self.reader:
            raise Exception("OCR service not properly initialized")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        start_time = time.time()
        
        try:
            # Preprocess image
            processed_image = self._preprocess_image(image_path)
            
            # Extract text with EasyOCR
            results = self.reader.readtext(processed_image)
            
            # Process results
            extracted_text, confidence = self._process_ocr_results(results)
            
            # Record metrics
            duration = time.time() - start_time
            self.metrics.record_request_duration('ocr_extraction', duration)
            self.metrics.increment_request_counter('ocr_extraction', 'success')
            
            logger.info(f"OCR extraction completed: {len(extracted_text)} chars, confidence: {confidence:.2f}")
            return extracted_text
            
        except Exception as e:
            self.metrics.increment_request_counter('ocr_extraction', 'error')
            logger.error(f"OCR extraction failed: {str(e)}")
            raise Exception(f"Text extraction failed: {str(e)}")
    
    def extract_text_detailed(self, image_path: str) -> OCRResult:
        """
        Extract text with detailed result information.
        
        Args:
            image_path: Path to image file
        
        Returns:
            OCRResult object with detailed information
        """
        start_time = time.time()
        
        try:
            text = self.extract_text(image_path)
            duration = time.time() - start_time
            
            # Calculate overall confidence (simplified)
            confidence = 0.8 if len(text) > 10 else 0.5
            
            return OCRResult(
                text=text,
                confidence=confidence,
                language=self.languages[0] if self.languages else 'en',
                processing_time=duration
            )
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Detailed OCR extraction failed: {str(e)}")
            
            # Return empty result on failure
            return OCRResult(
                text="",
                confidence=0.0,
                language=self.languages[0] if self.languages else 'en',
                processing_time=duration
            )
    
    def _preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess image for better OCR results.
        
        Args:
            image_path: Path to input image
        
        Returns:
            Preprocessed image as numpy array
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert to RGB (EasyOCR expects RGB)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Apply preprocessing pipeline
            processed = self._enhance_image_quality(image)
            processed = self._improve_contrast(processed)
            processed = self._noise_reduction(processed)
            
            return processed
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {str(e)}")
            # Return original image if preprocessing fails
            try:
                return cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
            except:
                raise Exception(f"Could not process image: {image_path}")
    
    def _enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """Enhance image quality using PIL."""
        try:
            # Convert to PIL Image
            pil_image = Image.fromarray(image)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(pil_image)
            pil_image = enhancer.enhance(1.2)
            
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(pil_image)
            pil_image = enhancer.enhance(1.1)
            
            # Convert back to numpy array
            return np.array(pil_image)
            
        except Exception as e:
            logger.warning(f"Image enhancement failed: {str(e)}")
            return image
    
    def _improve_contrast(self, image: np.ndarray) -> np.ndarray:
        """Improve image contrast using CLAHE."""
        try:
            # Convert to grayscale for CLAHE
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Convert back to RGB
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
            
        except Exception as e:
            logger.warning(f"Contrast improvement failed: {str(e)}")
            return image
    
    def _noise_reduction(self, image: np.ndarray) -> np.ndarray:
        """Apply noise reduction."""
        try:
            # Apply bilateral filter for noise reduction while preserving edges
            filtered = cv2.bilateralFilter(image, 9, 75, 75)
            return filtered
            
        except Exception as e:
            logger.warning(f"Noise reduction failed: {str(e)}")
            return image
    
    def _process_ocr_results(self, results: List) -> tuple[str, float]:
        """
        Process EasyOCR results into clean text.
        
        Args:
            results: EasyOCR results list
        
        Returns:
            Tuple of (extracted_text, average_confidence)
        """
        if not results:
            return "", 0.0
        
        text_parts = []
        confidences = []
        
        for (bbox, text, confidence) in results:
            # Filter by confidence threshold
            if confidence >= self.confidence_threshold:
                # Clean the text
                cleaned_text = self._clean_ocr_text(text)
                if cleaned_text:
                    text_parts.append(cleaned_text)
                    confidences.append(confidence)
        
        # Join text parts
        full_text = " ".join(text_parts)
        
        # Calculate average confidence
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return full_text, avg_confidence
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean OCR-extracted text."""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = " ".join(text.split())
        
        # Remove very short fragments (likely noise)
        if len(text) < 2:
            return ""
        
        # Remove common OCR artifacts
        text = text.replace('|', 'I')  # Common misreading
        text = text.replace('0', 'O')  # In ingredient names, often O not 0
        
        return text.strip()
    
    def extract_from_multiple_images(self, image_paths: List[str]) -> str:
        """
        Extract text from multiple images and combine.
        
        Args:
            image_paths: List of image file paths
        
        Returns:
            Combined extracted text
        """
        all_text = []
        
        for image_path in image_paths:
            try:
                text = self.extract_text(image_path)
                if text:
                    all_text.append(text)
            except Exception as e:
                logger.warning(f"Failed to extract from {image_path}: {str(e)}")
                continue
        
        return " ".join(all_text)
    
    def is_available(self) -> bool:
        """Check if OCR service is available."""
        return self.reader is not None
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported image formats."""
        return ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']
    
    def validate_image(self, image_path: str) -> bool:
        """
        Validate that image can be processed.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Boolean indicating if image is valid
        """
        try:
            # Check file exists
            if not os.path.exists(image_path):
                return False
            
            # Check file extension
            _, ext = os.path.splitext(image_path.lower())
            if ext not in self.get_supported_formats():
                return False
            
            # Try to load image
            image = cv2.imread(image_path)
            return image is not None
            
        except Exception:
            return False
