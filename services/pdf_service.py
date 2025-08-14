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
