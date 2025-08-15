# services/ocr_service.py
from __future__ import annotations
import re, math, base64, json
from typing import List, Dict, Any, Tuple, Optional, Union

import numpy as np
import cv2
import easyocr

from services.ingredient_service import parse_and_canonicalize, tokenize_ingredients

# ---------- EasyOCR reader (CPU) ----------
_reader = easyocr.Reader(["en"], gpu=False)

# ---------- public API ----------

def extract_text_from_image(file_or_dataurl, crop: Optional[Union[str, Dict[str,int]]] = None, auto_dewarp: bool = True) -> str:
    """
    Backward-compatible: returns a single cleaned text string.
    Accepts:
      - Flask FileStorage (request.files['file'])
      - base64 data URL string (from webcam)
    Optional:
      - crop: dict or "x1,y1,x2,y2"
    """
    out = extract_ingredients_from_image(file_or_dataurl, crop=crop, auto_dewarp=auto_dewarp)
    return out.get("clean_text", "") or out.get("raw_text", "")

def extract_ingredients_from_image(file_or_dataurl, crop: Optional[Union[str, Dict[str,int]]] = None, auto_dewarp: bool = True) -> Dict[str, Any]:
    """
    Rich OCR:
      - accepts file upload or data URL
      - optional crop
      - deskew + CLAHE + adaptive/OTSU + morphology
      - optional auto-dewarp for wide labels
      - canonicalization via alias map
    Returns:
      {
        raw_text, clean_text, tokens, canonical, boxes, avg_conf,
        debug: {angle, used_dewarp, aspect_ratio}
      }
    """
    img_bgr = _load_bgr(file_or_dataurl)
    if crop:
        img_bgr = _apply_crop(img_bgr, crop)

    used_dewarp = False
    if auto_dewarp and _needs_dewarp(img_bgr):
        dewarped = _try_dewarp(img_bgr)
        if dewarped is not None:
            img_bgr = dewarped
            used_dewarp = True

    proc, angle = _preprocess(img_bgr)  # returns binarized image + deskew angle

    # Fast OCR with optimized settings for performance
    results = _reader.readtext(
        proc,
        detail=True,
        paragraph=False,
        width_ths=0.8,    # Increased for faster processing
        text_threshold=0.8,  # Higher threshold for speed
        low_text=0.5,     
        link_threshold=0.5   
    )
    
    # Single fallback attempt if no results
    if not results:
        results = _reader.readtext(
            img_bgr,  
            detail=True,
            paragraph=False,
            width_ths=0.8,
            text_threshold=0.8,
            low_text=0.5,
            link_threshold=0.4   
        )
    
    # If still no results, try very permissive settings
    if not results:
        results = _reader.readtext(
            proc,
            detail=True,
            paragraph=False, 
            width_ths=0.1,
            text_threshold=0.1,
            low_text=0.1,
            link_threshold=0.1   
        )
    boxes, texts, confs = _collect_readtext(results)
    raw_text = " ".join(texts).strip()

    section = _extract_ingredient_section(raw_text)
    clean_text = _clean_ingredient_text(section)

    tokens = tokenize_ingredients(clean_text)
    canonical = parse_and_canonicalize(clean_text)

    avg_conf = float(np.mean(confs)) if confs else 0.0
    h, w = img_bgr.shape[:2]
    
    def make_json_safe(obj):
        """Convert numpy types to Python types for JSON serialization"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: make_json_safe(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_json_safe(item) for item in obj]
        else:
            return obj
    
    result = {
        "raw_text": str(raw_text),
        "clean_text": ", ".join(str(t).capitalize() for t in tokens),
        "tokens": [str(t) for t in tokens],
        "canonical": [str(c) for c in canonical],
        "boxes": boxes,
        "avg_conf": round(float(avg_conf), 3),
        "debug": {
            "angle": round(float(angle), 2),
            "used_dewarp": bool(used_dewarp),
            "aspect_ratio": round(float(w) / max(1, float(h)), 2)
        }
    }
    
    return make_json_safe(result)

# ---------- loaders & utils ----------

def _load_bgr(file_or_dataurl) -> np.ndarray:
    """Accepts FileStorage or 'data:image/jpeg;base64,...' string."""
    if hasattr(file_or_dataurl, "read"):  # FileStorage
        data = file_or_dataurl.read()
    elif isinstance(file_or_dataurl, (bytes, bytearray)):
        data = bytes(file_or_dataurl)
    elif isinstance(file_or_dataurl, str) and file_or_dataurl.startswith("data:image"):
        # data URL
        b64 = file_or_dataurl.split(",", 1)[1]
        data = base64.b64decode(b64)
    else:
        raise ValueError("Unsupported input: pass a FileStorage or a base64 data URL.")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img

def _parse_crop(crop: Union[str, Dict[str,int], None]) -> Optional[Tuple[int,int,int,int]]:
    if crop is None:
        return None
    if isinstance(crop, str):
        try:
            x1, y1, x2, y2 = [int(v) for v in crop.split(",")]
            return x1, y1, x2, y2
        except Exception:
            return None
    if isinstance(crop, dict):
        try:
            return int(crop["x1"]), int(crop["y1"]), int(crop["x2"]), int(crop["y2"])
        except Exception:
            return None
    return None

def _apply_crop(img: np.ndarray, crop: Union[str, Dict[str,int]]) -> np.ndarray:
    h, w = img.shape[:2]
    parsed = _parse_crop(crop)
    if not parsed:
        return img
    x1, y1, x2, y2 = parsed
    # normalize & clamp
    x1, x2 = sorted([max(0, x1), min(w, x2)])
    y1, y2 = sorted([max(0, y1), min(h, y2)])
    if x2 - x1 < 10 or y2 - y1 < 10:
        return img
    return img[y1:y2, x1:x2]

def _needs_dewarp(img: np.ndarray) -> bool:
    h, w = img.shape[:2]
    return (w / max(1, h)) > 2.5  # wide label → likely curved/perspective

def _try_dewarp(img: np.ndarray) -> Optional[np.ndarray]:
    """Attempt perspective correction using largest contour rectangle."""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect).astype(np.int32)

        width = int(rect[1][0]); height = int(rect[1][1])
        if width <= 0 or height <= 0:
            return None
        src_pts = box.astype("float32")
        dst_pts = np.array([[0, height - 1], [0, 0], [width - 1, 0], [width - 1, height - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, M, (width, height))
        return warped
    except Exception:
        return None

# ---------- preprocessing & OCR helpers ----------

def _preprocess(img_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    upscale if small → grayscale → CLAHE → denoise → deskew → threshold → close
    Returns (binary_image, deskew_angle_degrees)
    """
    h, w = img_bgr.shape[:2]
    scale = 2.0 if max(h, w) < 1200 else 1.5
    img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, 7, 60, 60)

    angle = _estimate_skew_angle(gray)
    if abs(angle) > 0.3:
        gray = _rotate_bound(gray, -angle)

    if gray.var() > 300:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 35, 15)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Upsize once more for tiny fonts (helps CRAFT)
    th = cv2.resize(th, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    return th, angle

def _estimate_skew_angle(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                            minLineLength=int(0.25 * max(gray.shape)),
                            maxLineGap=20)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx = x2 - x1
        if dx == 0:
            continue
        dy = y2 - y1
        ang = math.degrees(math.atan2(dy, dx))
        if -30 <= ang <= 30:
            angles.append(ang)
    return float(np.median(angles)) if angles else 0.0

def _rotate_bound(image: np.ndarray, angle: float) -> np.ndarray:
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(M[0, 0]); sin = abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2) - center[0]
    M[1, 2] += (nH / 2) - center[1]
    return cv2.warpAffine(image, M, (nW, nH), flags=cv2.INTER_CUBIC, borderValue=255)

def _collect_readtext(results) -> Tuple[List[Dict[str, Any]], List[str], List[float]]:
    boxes, texts, confs = [], [], []
    for item in results:
        if len(item) == 3:
            bbox, text, conf = item
        else:
            bbox, text, conf = item[0], item[1], item[2] if len(item) > 2 else 0.0
        xys = np.array(bbox, dtype=np.float32)
        xs, ys = xys[:, 0], xys[:, 1]
        w = max(xs) - min(xs); h = max(ys) - min(ys)
        area = w * h
        if area < 400 or w == 0 or h == 0:
            continue
        ar = w / h
        if ar < 0.5 or ar > 15:
            continue
        conf = 0.0 if conf is None else float(conf)
        if conf < 0.35:
            continue
        # Convert bbox to JSON-serializable format
        if isinstance(bbox, np.ndarray):
            bbox_list = bbox.tolist()
        else:
            bbox_list = [[float(x), float(y)] for x, y in bbox]
        boxes.append({"bbox": bbox_list, "text": str(text), "conf": float(conf)})
        texts.append(text)
        confs.append(conf)
    return boxes, texts, confs

# ---- ingredient text isolation + cleanup ----

_SECTION_PATTERNS = [
    r"ingredients?[:\s]+([^.!?]+)",   # Capture after "Ingredients:"
    r"water[,\s]+mineral\s+oil[,\s]+([^.!?]+)",  # Water, Mineral Oil pattern
    r"water[,\s]+([^.!?]*mineral\s+oil[^.!?]*)",  # Water followed by mineral oil
    r"mineral\s+oil[,\s]+isohexadecane[,\s]+([^.!?]+)",  # Starting with mineral oil
    r"glycerin[,\s]+isopropyl[,\s]+([^.!?]+)",     # Glycerin, Isopropyl pattern
]

def _extract_ingredient_section(text: str) -> str:
    t = text or ""
    
    # Find the LAST occurrence of "Ingredlents:" or "Ingredients:" and extract what follows
    # This handles the specific case where OCR captures multiple ingredient mentions
    last_ingredient_pos = max(
        t.lower().rfind('ingredients:'),
        t.lower().rfind('ingredlents:'),
        t.lower().rfind('ingredient:')
    )
    
    if last_ingredient_pos != -1:
        # Find the colon position and extract everything after it
        colon_pos = t.find(':', last_ingredient_pos)
        if colon_pos != -1:
            after_colon = t[colon_pos + 1:].strip()
            print(f"Found last ingredient section at pos {last_ingredient_pos}")
            print(f"Extracted after colon: '{after_colon[:100]}...'")
            
            # Remove any trailing period or end markers and clean up
            after_colon = re.sub(r'\s*[\.\d]*$', '', after_colon).strip()
            
            if len(after_colon) > 3:
                return after_colon
    
    print("No standard ingredient section found, trying alternative patterns...")
    
    # New pattern: Look for text containing ingredient names (like the current OCR)
    # Pattern for "EOP: CARBOMER, DIMETHICONE..." format
    eop_pattern = r"(?:eop|inci)[:\s]*([a-z\s,;:]+(?:carbomer|dimethicone|sodium|paraben|hyaluronic|ceramide)[^.!?]*)"
    m = re.search(eop_pattern, t, flags=re.IGNORECASE)
    if m:
        extracted = m.group(1).strip()
        print(f"Found EOP/INCI pattern: '{extracted[:100]}...'")
        return extracted
    
    # Look for ingredient-rich text (contains multiple known ingredients)
    known_ingredients = ['carbomer', 'dimethicone', 'sodium', 'paraben', 'hyaluronic', 'ceramide', 'tocopherol', 'glycerin', 'water']
    ingredient_count = sum(1 for ing in known_ingredients if ing.lower() in t.lower())
    
    if ingredient_count >= 3:
        # Extract the main ingredient part - look for comma-separated lists
        lines = [line.strip() for line in t.split('.') if ',' in line and len(line) > 20]
        for line in lines:
            if any(ing.lower() in line.lower() for ing in known_ingredients[:5]):
                # Clean up the line
                line = re.sub(r'^[^:]*:', '', line).strip()  # Remove everything before first colon
                print(f"Found ingredient-rich line: '{line[:100]}...'")
                return line
    
    # Fallback: Look for the exact NIVEA pattern
    tl = t.lower()
    nivea_pattern = r"(water[,\s]+mineral\s+oil[,\s]+isohexadecane[^.!?]*)"
    m = re.search(nivea_pattern, tl, flags=re.IGNORECASE)
    if m:
        print(f"Found NIVEA pattern: '{m.group(1)}'")
        return m.group(1)
    
    print("No ingredient section found")
    return ""

def _clean_ingredient_text(text: str) -> str:
    if not text:
        return ""
    t = re.sub(r"[^\w\s,\(\)\-\/]", " ", text)
    t = re.sub(r"\s+", " ", t).strip()
    parts = [p.strip() for p in re.split(r"[,;]\s*", t) if p.strip()]
    out = []
    for p in parts:
        p = re.sub(r"^[\W_]+|[\W_]+$", "", p)
        if len(p) < 3 or p.isdigit():
            continue
        out.append(p)
    seen, uniq = set(), []
    for x in out:
        k = x.lower()
        if k not in seen:
            uniq.append(k); seen.add(k)
    return ", ".join(uniq)
