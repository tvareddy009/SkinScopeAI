# services/ocr_service.py
from __future__ import annotations
import numpy as np, cv2, easyocr, re
from typing import Tuple, List

# Create the EasyOCR reader once (CPU mode on Mac)
_reader = easyocr.Reader(['en'], gpu=False, verbose=False)

def extract_text_from_image(file_storage) -> str:
    """
    Accepts a Flask/Werkzeug FileStorage (or any .read()-able object).
    Returns clean ingredient text extracted via OCR.
    """
    # Read bytes -> np array -> decode image (BGR)
    data = file_storage.read()
    if hasattr(file_storage, "seek"):
        try:
            file_storage.seek(0)  # reset pointer for any later reads
        except Exception:
            pass

    img_arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode uploaded image")

    # ---- light preprocessing ----
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # ---- OCR ----
    # detail=True returns (bbox, text, confidence)
    results = _reader.readtext(thresh, detail=True, paragraph=False)

    # ---- postprocess ----
    clean_text = _clean_ocr_results(results)
    return clean_text


def _clean_ocr_results(results: List[tuple]) -> str:
    """
    Keep only confident detections and extract the ingredient section.
    """
    if not results:
        return ""

    all_text: List[str] = []
    for item in results:
        # Expect (bbox, text, conf)
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        _, text, conf = item
        try:
            conf_val = float(conf)
        except Exception:
            conf_val = 0.0
        if conf_val > 0.65 and isinstance(text, str):
            all_text.append(text)

    full_text = " ".join(all_text)
    ingredient_text = _extract_ingredient_section(full_text)
    clean_ingredients = _clean_ingredient_text(ingredient_text)
    return clean_ingredients


def _extract_ingredient_section(text: str) -> str:
    """
    Extract the actual ingredient list from the OCR blob.
    """
    text_lower = text.lower()

    # Drop leading SKU/batch noise like "2021500-"
    text_lower = re.sub(r'^\s*\d{5,}[-\s]*', '', text_lower)

    # If "ingredients" exists, keep everything after it
    m = re.search(r'ingredients?[:\s]*', text_lower, re.IGNORECASE)
    if m:
        text_lower = text_lower[m.end():]

    stop_tail = r'(?:directions?|caution|warning|for external|keep out|www\.|questions|\d{3}[-\s]?\d{3}[-\s]?\d{4})'

    patterns = [
        rf'ingredients?[:\s]*([^.]*?)(?:{stop_tail})',
        rf'aqua[/\s]*water[^.]*?(?:{stop_tail})',
        rf'water[^.]*?(?:{stop_tail})',
    ]

    for pattern in patterns:
        match = re.search(pattern, text_lower, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1) if match.lastindex else match.group(0)

    # Heuristic: if we see common ingredients, strip instructions that follow
    if any(w in text_lower for w in ['aqua', 'water', 'glycerin', 'cetyl', 'sodium']):
        cleaned = re.sub(
            rf'({stop_tail}).*', '', text_lower, flags=re.IGNORECASE | re.DOTALL
        )
        return cleaned

    return text_lower


def _clean_ingredient_text(text: str) -> str:
    """
    Normalize and split the ingredient list; fix common OCR artifacts.
    """
    if not text:
        return ""

    # Keep letters/numbers/spaces and common punctuation; normalize whitespace
    text = re.sub(r'[^\w\s,()\-\/]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # De-hyphenate line-break artifacts and newlines
    text = text.replace('- \n', '').replace('-\n', '').replace('\n', ' ').replace('- ', ' ')

    # Insert spaces where words are glued (e.g., PotassiumPhosphate)
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)          # a→A
    text = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])', ' ', text)     # ALLCAPS→CapWord

    # Normalize commas
    text = re.sub(r'\s*,\s*', ', ', text)
    text = re.sub(r',\s*,+', ', ', text)

    ingredients: List[str] = []
    for part in re.split(r'[,;]\s*', text):
        part = part.strip()
        if not part:
            continue
        # Skip junk
        if len(part) < 3 or part.isdigit() or re.fullmatch(r'\d+\s*', part):
            continue

        # Trim leading/trailing non-word noise
        part = re.sub(r'^[\W_]+', '', part)
        part = re.sub(r'[\W_]+$', '', part)
        if len(part) < 3:
            continue

        # Title-case (for readability), then restore known acronyms
        part = part.title()

        ACRONYM_RULES = [
            (r'\bEdta\b', 'EDTA'),
            (r'\bBht\b', 'BHT'),
            (r'\bBha\b', 'BHA'),
            (r'\bSls\b', 'SLS'),
            (r'\bSles\b', 'SLES'),
            (r'\bUva\b', 'UVA'),
            (r'\bUvb\b', 'UVB'),
            (r'\bPeg-(\d+)\b', r'PEG-\1'),
            (r'\bPpg-(\d+)\b', r'PPG-\1'),
        ]
        for pat, rep in ACRONYM_RULES:
            part = re.sub(pat, rep, part)

        # Fix common OCR confusions
        part = _fix_common_ocr_mistakes(part)

        if part:
            ingredients.append(part)

    # Dedup while preserving order
    seen = set()
    unique: List[str] = []
    for ing in ingredients:
        key = ing.lower()
        if key not in seen:
            seen.add(key)
            unique.append(ing)

    return ", ".join(unique)


def _fix_common_ocr_mistakes(ingredient: str) -> str:
    """
    Fix frequent OCR mistakes by mapping substrings to canonical forms.
    """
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
        'lactic acid': 'Lactic Acid',
    }

    lower = ingredient.lower()
    for needle, canon in corrections.items():
        if needle in lower:
            return canon
    return ingredient
