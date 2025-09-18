# services/pdf_service.py
"""
PDF ingestion helpers.
- ingest_papers(files): save uploaded PDFs into research_papers/
- ingest_paths(paths): save PDFs from local paths (dev convenience)
- rebuild_index(): rebuilds retrieval indices after new uploads
"""

from __future__ import annotations
import os, shutil
from typing import List, Iterable
from werkzeug.datastructures import FileStorage
import logging
try:
    import fitz  # PyMuPDF
except ImportError:
    import pymupdf as fitz
import numpy as np, cv2, pytesseract
logger = logging.getLogger(__name__)

# repo structure: services/ -> ../research_papers
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
PAPERS_DIR = os.path.join(BASE_DIR, "research_papers")
os.makedirs(PAPERS_DIR, exist_ok=True)

def ingest_papers(files: Iterable[FileStorage]) -> int:
    """
    Save uploaded PDFs (Flask FileStorage) to research_papers/.
    Returns number of files saved.
    """
    count = 0
    for f in files:
        name = (f.filename or "").strip()
        if not name or not name.lower().endswith(".pdf"):
            continue
        dest = os.path.join(PAPERS_DIR, os.path.basename(name))
        f.save(dest)
        count += 1
    return count

def ingest_paths(paths: List[str]) -> int:
    """
    Dev helper: copy local filesystem PDFs into research_papers/.
    """
    count = 0
    for p in paths:
        if not p.lower().endswith(".pdf") or not os.path.exists(p):
            continue
        dest = os.path.join(PAPERS_DIR, os.path.basename(p))
        shutil.copy2(p, dest)
        count += 1
    return count

def rebuild_index() -> int:
    """
    Rebuild hybrid retrieval indices after adding/removing PDFs.
    """
    from services.retrieval.retrieval_service import rebuild_indices
    return rebuild_indices()
# ---------- Back-compat for scripts/build_index.py ----------
# If your module defines functions extract_text/extract_metadata/chunk_text,
# this wrapper exposes the same API as a class.
# ---------- Back-compat for scripts/build_index.py ----------
# Add robust text extraction with OCR fallback, plus metadata + chunking.

def extract_text(pdf_path: str, ocr_if_needed: bool = True, dpi: int = 260) -> str:
    """
    Extract text from a PDF. If the PDF has little/no selectable text,
    render pages to images and OCR them.
    """
    try:
        with fitz.open(pdf_path) as doc:
            # 1) Try normal text layer first
            page_texts = [(page.get_text("text") or "") for page in doc]
            text = "\n".join(page_texts)
            if (not ocr_if_needed) or len(text.strip()) >= 100:
                return text.strip()

            # 2) OCR fallback for image-only PDFs
            ocr_pages = []
            for page in doc:
                # Rasterize page at higher DPI for better OCR
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

                # Normalize to RGB
                if pix.n == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
                elif pix.n == 1:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

                # Light preprocessing
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                gray = cv2.bilateralFilter(gray, 9, 75, 75)
                th = cv2.adaptiveThreshold(
                    gray, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                    11, 2
                )

                # OCR (PSM 6 = uniform text block)
                page_text = pytesseract.image_to_string(th, config="--psm 6")
                ocr_pages.append(page_text)

            ocr_text = "\n".join(ocr_pages).strip()
            if not ocr_text:
                logger.warning(f"OCR produced no text for {pdf_path}")
            return ocr_text

    except Exception as e:
        logger.error(f"PDF text extraction failed for {pdf_path}: {e}")
        return ""


def extract_metadata(pdf_path: str) -> dict:
    """Return basic metadata with safe fallbacks."""
    try:
        with fitz.open(pdf_path) as doc:
            meta = doc.metadata or {}
            return {
                "title": meta.get("title") or os.path.basename(pdf_path),
                "author": meta.get("author") or "",
                "file_size": os.path.getsize(pdf_path) if os.path.exists(pdf_path) else 0,
                "page_count": len(doc),
            }
    except Exception as e:
        logger.warning(f"Metadata extraction failed for {pdf_path}: {e}")
        return {
            "title": os.path.basename(pdf_path),
            "author": "",
            "file_size": 0,
            "page_count": 0
        }


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100):
    """
    Split text into overlapping chunks for retrieval indexing.
    Returns a list of dicts: {'text', 'start', 'end'}.
    """
    chunks = []
    if not text:
        return chunks
    n = len(text)
    i = 0
    while i < n:
        j = min(n, i + chunk_size)
        chunks.append({"text": text[i:j], "start": i, "end": j})
        if j >= n:
            break
        i = j - overlap
    return chunks


class PDFService:
    """Class interface expected by scripts/build_index.py"""
    def extract_text(self, pdf_path: str) -> str:
        return extract_text(pdf_path)

    def extract_metadata(self, pdf_path: str) -> dict:
        return extract_metadata(pdf_path)

    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100):
        return chunk_text(text, chunk_size, overlap)
# ------------------------------------------------------------
