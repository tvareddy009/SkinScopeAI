# services/ocr_service.py
from __future__ import annotations
import numpy as np, cv2, easyocr, re
from typing import List

# Initialize once (CPU)
_reader = easyocr.Reader(['en'], gpu=False)

def extract_text_from_image(file_storage) -> str:
    """
    Accepts a Flask/Werkzeug FileStorage or any file-like object with .read().
    Returns clean ingredient text extracted from OCR.
    """
    data = file_storage.read()
    img = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    # Enhanced image preprocessing for better OCR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Apply adaptive thresholding for better text recognition
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    # Extract text with detailed output for better processing
    results = _reader.readtext(thresh, detail=True, paragraph=False)
    
    # Clean and extract only ingredient-related text
    clean_text = _clean_ocr_results(results)
    
    return clean_text

def _clean_ocr_results(results) -> str:
    """
    Clean OCR results to extract only clean ingredient names.
    Removes OCR artifacts, directions, warnings, and other non-ingredient text.
    """
    if not results:
        return ""
    
    # Extract text from OCR results
    all_text = []
    for (bbox, text, confidence) in results:
        if confidence > 0.5:  # Only include confident detections
            all_text.append(text)
    
    # Join all text
    full_text = " ".join(all_text)
    
    # Find ingredient sections using common patterns
    ingredient_text = _extract_ingredient_section(full_text)
    
    # Clean the ingredient text
    clean_ingredients = _clean_ingredient_text(ingredient_text)
    
    return clean_ingredients

def _extract_ingredient_section(text: str) -> str:
    """
    Extract the actual ingredient list from product text.
    """
    # Common ingredient section indicators
    ingredient_patterns = [
        r'ingredients?[:\s]*([^.]*?)(?:directions?|caution|warning|for external|keep out|www\.|questions|\d{3}[-\s]?\d{3}[-\s]?\d{4})',
        r'aqua[/\s]*water[^.]*?(?:directions?|caution|warning|for external|keep out|www\.|questions|\d{3}[-\s]?\d{3}[-\s]?\d{4})',
        r'water[^.]*?(?:directions?|caution|warning|for external|keep out|www\.|questions|\d{3}[-\s]?\d{3}[-\s]?\d{4})'
    ]
    
    text_lower = text.lower()
    
    # Try each pattern
    for pattern in ingredient_patterns:
        match = re.search(pattern, text_lower, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1) if match.lastindex else match.group(0)
    
    # If no pattern found, try to extract by looking for common ingredient names
    if any(word in text_lower for word in ['aqua', 'water', 'glycerin', 'cetyl', 'sodium']):
        # Remove common non-ingredient phrases
        cleaned = re.sub(r'(directions?|apply|use|caution|warning|keep out|for external|avoid contact|rinse|physician|www\.|questions|\d{3}[-\s]?\d{3}[-\s]?\d{4}).*', '', text_lower, flags=re.IGNORECASE | re.DOTALL)
        return cleaned
    
    return text

def _clean_ingredient_text(text: str) -> str:
    """
    Clean ingredient text to remove OCR artifacts and get clean ingredient names.
    """
    if not text:
        return ""
    
    # Remove common OCR artifacts and noise
    text = re.sub(r'[^\w\s,\(\)\-/]', ' ', text)  # Keep only letters, numbers, spaces, commas, parentheses, hyphens, slashes
    text = re.sub(r'\s+', ' ', text)  # Collapse multiple spaces
    text = text.strip()
    
    # Split by common delimiters and clean each ingredient
    ingredients = []
    parts = re.split(r'[,;]\s*', text)
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
            
        # Skip if it's clearly not an ingredient (too short, numbers only, etc.)
        if len(part) < 3 or part.isdigit() or re.match(r'^\d+\s*$', part):
            continue
            
        # Clean individual ingredient name
        # Remove leading/trailing numbers and special chars
        part = re.sub(r'^[\d\s\W]+', '', part)
        part = re.sub(r'[\d\s\W]+$', '', part)
        
        # Skip if nothing meaningful remains
        if len(part) < 3:
            continue
            
        # Capitalize properly
        part = part.title()
        
        # Fix common OCR mistakes for known ingredients
        part = _fix_common_ocr_mistakes(part)
        
        if part:
            ingredients.append(part)
    
    # Remove duplicates while preserving order
    seen = set()
    clean_ingredients = []
    for ing in ingredients:
        if ing.lower() not in seen:
            clean_ingredients.append(ing)
            seen.add(ing.lower())
    
    return ", ".join(clean_ingredients)

def _fix_common_ocr_mistakes(ingredient: str) -> str:
    """
    Fix common OCR mistakes in ingredient names.
    """
    # Common OCR corrections
    corrections = {
        'aqua': 'Aqua',
        'water': 'Water',
        'glycerin': 'Glycerin',
        'glycerol': 'Glycerin',
        'cetyl alcohol': 'Cetyl Alcohol',
        'cetearyl alcohol': 'Cetearyl Alcohol',
        'sodium lauryl sulfate': 'Sodium Lauryl Sulfate',
        'sodium laureth sulfate': 'Sodium Laureth Sulfate',
        'phenoxyethanol': 'Phenoxyethanol',
        'methylparaben': 'Methylparaben',
        'propylparaben': 'Propylparaben',
        'fragrance': 'Fragrance',
        'parfum': 'Parfum',
        'tocopherol': 'Tocopherol',
        'vitamin e': 'Vitamin E',
        'retinol': 'Retinol',
        'niacinamide': 'Niacinamide',
        'hyaluronic acid': 'Hyaluronic Acid',
        'salicylic acid': 'Salicylic Acid',
        'glycolic acid': 'Glycolic Acid',
        'lactic acid': 'Lactic Acid'
    }
    
    ingredient_lower = ingredient.lower()
    for mistake, correction in corrections.items():
        if mistake in ingredient_lower:
            return correction
    
    return ingredient
