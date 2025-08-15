# services/ocr_service.py
from __future__ import annotations
import io, re, math
from typing import List, Dict, Any, Tuple

import numpy as np
import cv2
import easyocr

from services.ingredient_service import parse_and_canonicalize, tokenize_ingredients

# ---------- EasyOCR reader (CPU) ----------
_reader = easyocr.Reader(["en"], gpu=False)

# ---------- public API ----------


def extract_text_from_image(file_storage) -> str:
    """
    Backward-compatible: returns a single cleaned text string.
    (Under the hood we now do deskew/contrast/threshold + cleanup.)
    """
    out = extract_ingredients_from_image(file_storage)
    # Return a plain, comma-separated line for legacy callers
    return out.get("clean_text", "") or out.get("raw_text", "")


def extract_ingredients_from_image(file_storage) -> Dict[str, Any]:
    """
    New, richer OCR:
      - robust preprocessing (deskew + CLAHE + threshold)
      - tuned EasyOCR params
      - regex cleanup
      - canonicalization via alias map
    Returns: {
      raw_text: str,
      clean_text: str,             # human-readable list (comma-separated)
      tokens: List[str],           # normalized tokens used by parser
      canonical: List[Dict],       # [{raw, canonical, tags[], match_score}]
      boxes: List[dict],           # OCR boxes for debugging
      avg_conf: float
    }
    """
    data = file_storage.read()
    img = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    # 1) preprocess (deskew + contrast + threshold)
    proc = _preprocess(img)

    # 2) OCR with tuned params (paragraph=True groups lines)
    results = _reader.readtext(
        proc,
        detail=True,
        paragraph=True,
        width_ths=0.6,  # join close words
        text_threshold=0.6,  # be stricter on text pixels
        low_text=0.3,
        link_threshold=0.5)

    # 3) collect boxes + confidences; filter tiny/odd aspect boxes
    boxes, texts, confs = _collect_readtext(results)
    raw_text = " ".join(texts).strip()

    # 4) try to isolate the ingredients section, then clean
    section = _extract_ingredient_section(raw_text)
    clean_text = _clean_ingredient_text(section)

    # 5) canonicalize via our alias map (fuzzy; adds tags)
    tokens = tokenize_ingredients(clean_text)
    canonical = parse_and_canonicalize(clean_text)

    avg_conf = float(np.mean(confs)) if confs else 0.0
    return {
        "raw_text": raw_text,
        "clean_text": ", ".join(t.capitalize() for t in tokens),
        "tokens": tokens,
        "canonical": canonical,
        "boxes": boxes,
        "avg_conf": round(avg_conf, 3)
    }


# ---------- helpers ----------


def _preprocess(img_bgr: np.ndarray) -> np.ndarray:
    """
    Robust preprocessing for product labels:
      - upscale for small fonts
      - grayscale + CLAHE contrast
      - denoise
      - deskew (Hough-based)
      - threshold (adaptive vs OTSU auto-select)
    Returns a binarized, deskewed image for OCR.
    """
    if img_bgr is None:
        raise ValueError("Empty image")
    # upscale if small
    h, w = img_bgr.shape[:2]
    scale = 2.0 if max(h, w) < 1200 else 1.5
    img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)),
                     interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE contrast (good for uneven lighting / glossy packs)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # mild denoise
    gray = cv2.bilateralFilter(gray, 7, 60, 60)

    # deskew
    angle = _estimate_skew_angle(gray)
    if abs(angle) > 0.3:
        gray = _rotate_bound(gray, -angle)

    # choose threshold: OTSU vs adaptive (depending on variance)
    if gray.var() > 300:  # high contrast → OTSU
        _, th = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # low contrast → adaptive
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 7)

    # light morphology to close gaps between letters (helps CRAFT)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    return th


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate rotation using Hough lines on edges (degrees)."""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges,
                            1,
                            np.pi / 180,
                            threshold=100,
                            minLineLength=int(0.25 * max(gray.shape)),
                            maxLineGap=20)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        if dx == 0:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        # prefer near-horizontal text lines
        if -30 <= ang <= 30:
            angles.append(ang)
    return float(np.median(angles)) if angles else 0.0


def _rotate_bound(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate without cropping."""
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2) - center[0]
    M[1, 2] += (nH / 2) - center[1]
    return cv2.warpAffine(image,
                          M, (nW, nH),
                          flags=cv2.INTER_CUBIC,
                          borderValue=255)


def _collect_readtext(
        results) -> Tuple[List[Dict[str, Any]], List[str], List[float]]:
    boxes, texts, confs = [], [], []
    for item in results:
        # EasyOCR may return (bbox, text, conf) or nested for paragraph
        if len(item) == 3:
            bbox, text, conf = item
        else:
            # paragraph mode sometimes nests; flatten
            bbox, text, conf = item[0], item[1], item[2] if len(
                item) > 2 else 0.0

        # Filter very tiny boxes / extreme aspect ratios
        xys = np.array(bbox, dtype=np.float32)
        xs, ys = xys[:, 0], xys[:, 1]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        area = w * h
        if area < 400 or w == 0 or h == 0:
            continue
        ar = w / h
        if ar < 0.5 or ar > 15:
            continue

        if conf is None: conf = 0.0
        if conf < 0.35:  # drop very low-confidence fragments
            continue

        boxes.append({"bbox": bbox, "text": text, "conf": float(conf)})
        texts.append(text)
        confs.append(float(conf))
    return boxes, texts, confs


# ---- ingredient text isolation + cleanup ----

_SECTION_PATTERNS = [
    r"ingredients?[:\s]*([^.]+)",  # capture up to a period
    r"aqua[/\s]*water[:\s]*([^.]+)",
    r"water[:\s]*([^.]+)",
]


def _extract_ingredient_section(text: str) -> str:
    t = text or ""
    tl = t.lower()
    for pat in _SECTION_PATTERNS:
        m = re.search(pat, tl, flags=re.IGNORECASE)
        if m and m.group(1).strip():
            return m.group(1)
    # strip common tail after directions/warnings/etc.
    tl = re.sub(
        r"(directions?|usage|apply|warning|caution|for external|avoid contact|keep out|www\.|questions|customer care).*",
        "",
        tl,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return tl


def _clean_ingredient_text(text: str) -> str:
    if not text:
        return ""
    # keep letters/numbers/space/comma/paren/hyphen/slash
    t = re.sub(r"[^\w\s,\(\)\-\/]", " ", text)
    t = re.sub(r"\s+", " ", t).strip()

    # split & tidy
    parts = [p.strip() for p in re.split(r"[,;]\s*", t) if p.strip()]
    out = []
    for p in parts:
        # trim leading/trailing junk
        p = re.sub(r"^[\W_]+|[\W_]+$", "", p)
        if len(p) < 3 or p.isdigit():
            continue
        out.append(p)
    # de-dupe preserving order
    seen, uniq = set(), []
    for x in out:
        k = x.lower()
        if k not in seen:
            uniq.append(k)
            seen.add(k)
    return ", ".join(uniq)
