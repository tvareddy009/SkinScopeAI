# services/ocr_service.py
from __future__ import annotations
import numpy as np, cv2, easyocr, re
from typing import List

# Initialize once (CPU)
_reader = easyocr.Reader(['en'], gpu=False)

def extract_text_from_image(file_storage) -> str:
    """
    Enhanced OCR pipeline: Complete text extraction → cleaning → ingredient extraction
    Accepts a Flask/Werkzeug FileStorage or any file-like object with .read().
    Returns clean ingredient text extracted from OCR.
    """
    data = file_storage.read()
    img = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    # STEP 1: COMPLETE TEXT EXTRACTION - Multiple image preprocessing approaches
    all_extracted_text = []
    
    # Method 1: Original image (high quality)
    results1 = _reader.readtext(img, detail=True, paragraph=False)
    all_extracted_text.extend([text for (bbox, text, conf) in results1 if conf > 0.3])
    
    # Method 2: Grayscale with noise reduction
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    results2 = _reader.readtext(gray, detail=True, paragraph=False)
    all_extracted_text.extend([text for (bbox, text, conf) in results2 if conf > 0.4])
    
    # Method 3: Adaptive thresholding for high contrast
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    results3 = _reader.readtext(thresh, detail=True, paragraph=False)
    all_extracted_text.extend([text for (bbox, text, conf) in results3 if conf > 0.4])
    
    # Method 4: Morphological operations for better text separation
    kernel = np.ones((1,1), np.uint8)
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    results4 = _reader.readtext(morph, detail=True, paragraph=False)
    all_extracted_text.extend([text for (bbox, text, conf) in results4 if conf > 0.4])
    
    # STEP 2: COMPREHENSIVE TEXT CLEANING
    complete_raw_text = " ".join(all_extracted_text)
    cleaned_full_text = _deep_clean_text(complete_raw_text)
    
    # STEP 3: INGREDIENT EXTRACTION from cleaned text
    ingredient_text = _extract_ingredient_section(cleaned_full_text)
    
    # STEP 4: FINAL INGREDIENT PROCESSING
    final_ingredients = _clean_ingredient_text(ingredient_text)
    
    return final_ingredients

def _deep_clean_text(raw_text: str) -> str:
    """
    STEP 2: Comprehensive text cleaning to remove OCR artifacts and noise
    """
    if not raw_text:
        return ""
    
    text = raw_text
    
    # Remove common OCR artifacts
    text = re.sub(r'[|\\/<>@#$%^&*()+=\[\]{}"]', ' ', text)  # Remove special chars
    text = re.sub(r'\d+(?:ml|oz|fl\s*oz|g|kg|lb|%)\b', ' ', text, flags=re.IGNORECASE)  # Remove measurements
    text = re.sub(r'\b(?:net\s*wt|net\s*weight|volume|size|lot\s*no|batch)\b[^.]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(?:made\s+in|manufactured|distributed|packaged)\b[^.]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(?:www\.|http|\.com|\.org|\.net)\S*', ' ', text, flags=re.IGNORECASE)  # Remove URLs
    text = re.sub(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b', ' ', text)  # Remove phone numbers
    text = re.sub(r'\b(?:upc|ean|barcode)\s*:?\s*\d+', ' ', text, flags=re.IGNORECASE)  # Remove barcodes
    
    # Fix common OCR mistakes
    text = re.sub(r'\bl\b(?=\w)', 'I', text)  # l -> I when followed by letters
    text = re.sub(r'\b0(?=[A-Za-z])', 'O', text)  # 0 -> O when before letters
    text = re.sub(r'(?<=\w)1(?=\w)', 'l', text)  # 1 -> l between letters
    
    # Clean up spacing and formatting
    text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Add space between camelCase
    
    return text.strip()

def _extract_ingredient_section(text: str) -> str:
    """
    STEP 3: Extract the actual ingredient list from cleaned product text using advanced patterns
    """
    if not text:
        return ""
    
    text_lower = text.lower()
    
    # Enhanced ingredient section detection patterns
    ingredient_patterns = [
        # Standard "Ingredients:" pattern
        r'ingredients?\s*[:\-]?\s*([^.]*?)(?:directions?|instruction|how to use|caution|warning|for external|keep out|store|avoid|discontinue|net\s*wt)',
        
        # Patterns starting with common first ingredients
        r'((?:aqua|water)[,\s/]*[^.]*?)(?:directions?|instruction|caution|warning|for external|keep out|store)',
        r'((?:cyclopentasiloxane|dimethicone|glycerin|cetyl alcohol)[^.]*?)(?:directions?|instruction|caution|warning)',
        
        # INCI format patterns (parenthetical chemical names)
        r'([a-z\s,()-]*(?:\([a-z\s,()-]+\)[a-z\s,()-]*){2,}[^.]*?)(?:directions?|instruction|caution)',
        
        # Comma-separated chemical names pattern
        r'([a-z][a-z\s,()-]*(?:[a-z]acid|[a-z]ate|[a-z]ide|[a-z]anol|[a-z]yl)[a-z\s,()-]*(?:,[a-z\s,()-]*){3,}[^.]*?)(?:directions?|instruction|caution)',
        
        # Long chemical sequences
        r'([a-z][a-z\s,()-]{50,}[^.]*?)(?:directions?|instruction|caution|warning)',
        
        # Fallback: Any comma-separated list with 5+ items
        r'([a-z][^.]*(?:,[^.,]{3,}){4,}[^.]*?)(?:directions?|instruction|caution|warning|for external)'
    ]
    
    # Try each pattern in order of specificity
    for pattern in ingredient_patterns:
        matches = re.finditer(pattern, text_lower, re.IGNORECASE | re.DOTALL)
        for match in matches:
            candidate = match.group(1).strip()
            # Validate that this looks like an ingredient list
            if _is_valid_ingredient_list(candidate):
                return candidate
    
    # If no specific pattern found, look for the longest comma-separated sequence
    comma_sequences = re.findall(r'[a-z][^.]*(?:,[^.,]{2,}){3,}[^.]*', text_lower)
    if comma_sequences:
        # Return the longest sequence as most likely to be ingredients
        return max(comma_sequences, key=len)
    
    # Last resort: return the whole text if it's not too long
    return text if len(text) < 1000 else text[:1000]

def _is_valid_ingredient_list(candidate: str) -> bool:
    """
    Validate that a text segment looks like a real ingredient list
    """
    if not candidate or len(candidate) < 20:
        return False
    
    # Count commas (ingredient separators)
    comma_count = candidate.count(',')
    if comma_count < 3:  # Need at least 4 ingredients
        return False
    
    # Check for chemical-sounding words
    chemical_indicators = ['acid', 'ate', 'yl', 'ide', 'anol', 'oxide', 'glycol', 'siloxane', 'dimethicone']
    chemical_count = sum(1 for indicator in chemical_indicators if indicator in candidate)
    
    # Check for common skincare ingredients
    common_ingredients = ['aqua', 'water', 'glycerin', 'alcohol', 'fragrance', 'parfum', 'sodium', 'cetyl', 'stearyl']
    common_count = sum(1 for ingredient in common_ingredients if ingredient in candidate)
    
    # Valid if has enough chemical words or common ingredients
    return chemical_count >= 2 or common_count >= 2

def _clean_ingredient_text(text: str) -> str:
    """
    STEP 4: Final ingredient text cleaning and formatting for LLM processing
    """
    if not text:
        return ""
    
    # Remove trailing non-ingredient text that might have been captured
    text = re.sub(r'(directions?|apply|use|caution|warning|keep out|for external|avoid contact|rinse|physician|www\.|questions|\d{3}[-\s]?\d{3}[-\s]?\d{4}).*', '', text, flags=re.IGNORECASE | re.DOTALL)
    
    # Remove common OCR artifacts and noise
    text = re.sub(r'[^\w\s,\(\)\-/]', ' ', text)  # Keep only letters, numbers, spaces, commas, parentheses, hyphens, slashes
    text = re.sub(r'\s+', ' ', text)  # Collapse multiple spaces
    
    # Fix common chemical name OCR errors
    text = re.sub(r'\bdimethicone\b', 'dimethicone', text, flags=re.IGNORECASE)
    text = re.sub(r'\bcetyl\s*alcohol\b', 'cetyl alcohol', text, flags=re.IGNORECASE)  
    text = re.sub(r'\bsodium\s*lauryl\s*sulfate\b', 'sodium lauryl sulfate', text, flags=re.IGNORECASE)
    text = re.sub(r'\bhyaluronic\s*acid\b', 'hyaluronic acid', text, flags=re.IGNORECASE)
    
    # Remove any remaining unwanted phrases
    unwanted_phrases = [
        'net wt', 'net weight', 'fl oz', 'made in', 'lot no', 'batch',
        'manufactured', 'distributed', 'packaged', 'questions', 'comments'
    ]
    
    for phrase in unwanted_phrases:
        text = re.sub(rf'\b{phrase}\b[^,]*', '', text, flags=re.IGNORECASE)
    
    # Clean up commas and spacing
    text = re.sub(r'\s*,\s*', ', ', text)  # Standardize comma spacing
    text = re.sub(r',+', ',', text)  # Remove duplicate commas  
    text = re.sub(r'^,|,$', '', text)  # Remove leading/trailing commas
    text = text.strip()
    
    return text
    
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
