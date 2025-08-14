# services/retrieval/retrieval_service.py
"""
Builds a hybrid retriever over research_papers/*.pdf:
- chunk pages into ~220-word segments
- BM25 keyword index (rank_bm25)
- Dense FAISS (all-MiniLM-L6-v2)
- Cross-encoder reranker (ms-marco-MiniLM-L-6-v2)

Public API:
- build_indices() -> int  (chunks count)
- rebuild_indices() -> int
- search_evidence(query: str, top_k=8) -> List[{snippet, citation, score}]
"""

from typing import List, Dict, Any
import os, glob
from pypdf import PdfReader

from .bm25_index import BM25Index
from .dense_index import DenseIndex
from .reranker import CrossReranker

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # .../services
PAPERS_DIR = os.path.join(BASE_DIR, "..", "research_papers")

# In-memory state
_TEXTS: List[str] = []
_META:  List[Dict[str, Any]] = []   # [{text, citation}]
_bm25 = BM25Index()
_dense = DenseIndex()
_rerank = CrossReranker()

def _chunk(text: str, max_words: int = 220) -> List[str]:
    words = (text or "").split()
    out, buf = [], []
    for w in words:
        buf.append(w)
        if len(buf) >= max_words:
            out.append(" ".join(buf)); buf = []
    if buf:
        out.append(" ".join(buf))
    return out

def _scan_pdfs() -> None:
    global _TEXTS, _META
    _TEXTS, _META = [], []
    os.makedirs(PAPERS_DIR, exist_ok=True)
    pdfs = sorted(glob.glob(os.path.join(PAPERS_DIR, "*.pdf")))
    for path in pdfs:
        try:
            reader = PdfReader(path)
        except Exception:
            continue
        fname = os.path.basename(path)
        for pi, page in enumerate(reader.pages):
            try:
                raw = page.extract_text() or ""
            except Exception:
                raw = ""
            if not raw.strip():
                continue
            for ch in _chunk(raw, 220):
                _META.append({"text": ch, "citation": f"{fname}:{pi+1}"})
                _TEXTS.append(ch)

def build_indices() -> int:
    _scan_pdfs()
    _bm25.build(_TEXTS)
    _dense.build(_TEXTS)
    return len(_TEXTS)

def rebuild_indices() -> int:
    return build_indices()

# Build at import so the app can search immediately
build_indices()

def search_evidence(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    if not _TEXTS:
        return []
    # Recall stage: union of BM25 and Dense top-50
    bm = _bm25.search(query, top_n=50)
    dn = _dense.search(query, top_n=50)
    cand_ids = []
    seen = set()
    for i, _ in bm + dn:
        if i not in seen:
            cand_ids.append(i); seen.add(i)

    # Rerank
    cand_texts = [_META[i]["text"] for i in cand_ids]
    ranked = _rerank.rerank(query, cand_texts, top_k=top_k)

    # Map back to meta
    out: List[Dict[str, Any]] = []
    for local_idx, score in ranked:
        gid = cand_ids[local_idx]
        m = _META[gid]
        out.append({
            "snippet": (m["text"][:280] + ("…" if len(m["text"]) > 280 else "")),
            "citation": m["citation"],
            "score": float(score),
        })
    return out
