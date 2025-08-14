# services/ingredient_service.py
"""
Utilities to:
- tokenize raw ingredient text into a clean list
- canonicalize each item to INCI-like names using alias_map.csv + fuzzy match
- tag hazards (sulfate/paraben/retinoid/AHA/BHA/fragrance/essential_oil/uv_filter/peroxide/preservative)

Primary functions you'll use:
- tokenize_ingredients(text) -> List[str]
- parse_and_canonicalize(text) -> List[Dict]  # [{raw, canonical, tags[], match_score}]
- canonicalize_all(names) -> List[Dict]
"""

from __future__ import annotations
import csv, os, re
from typing import List, Dict
from rapidfuzz import process, fuzz

# ---- load alias map ---------------------------------------------------------
_ALIAS_MAP: Dict[str, Dict] = {}  # alias -> {"canonical": str, "tags": [..]}
_CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "alias_map.csv")

if os.path.exists(_CSV_PATH):
    with open(_CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            alias = (row.get("alias") or "").strip().lower()
            if not alias:
                continue
            canonical = (row.get("canonical") or "").strip()
            tags = []
            raw_tags = row.get("tags") or ""
            if raw_tags:
                tags = [t.strip() for t in raw_tags.split("|") if t.strip()]
            _ALIAS_MAP[alias] = {"canonical": canonical, "tags": tags}

# ---- tokenization & normalization ------------------------------------------
_SPLIT_RE = re.compile(r"[;,\n]+")
_PARENS_RE = re.compile(r"\(.*?\)")

def tokenize_ingredients(text: str) -> List[str]:
    """
    Split by comma/semicolon/newline; strip parenthetical notes and non-letter chars (keep hyphens/spaces).
    Lowercase; collapse whitespace.
    """
    parts = _SPLIT_RE.split(text or "")
    cleaned: List[str] = []
    for p in parts:
        p = _PARENS_RE.sub("", p)                # remove (parenthetical)
        p = re.sub(r"[^a-zA-Z0-9\-\s]", " ", p)  # keep letters/digits/hyphen/space
        p = re.sub(r"\s+", " ", p).strip().lower()
        if p:
            cleaned.append(p)
    return cleaned

# ---- hazard tagging rules ---------------------------------------------------
def _hazard_tags_for_name(name: str) -> List[str]:
    n = name.lower()
    tags: List[str] = []
    if "sulfate" in n: tags += ["sulfate", "surfactant"]
    if "paraben" in n: tags += ["paraben", "preservative"]
    if any(k in n for k in ["retinol","tretinoin","adapalene","retinal","retinoate"]): tags += ["retinoid"]
    if "salicylic" in n or "beta hydroxy" in n: tags += ["bha","exfoliant"]
    if any(k in n for k in ["glycolic","lactic","mandelic","citric","tartaric"]): tags += ["aha","exfoliant"]
    if any(k in n for k in ["fragrance","parfum","perfume","linalool","limonene"]): tags += ["fragrance"]
    if "essential oil" in n: tags += ["essential_oil"]
    if "benzoyl peroxide" in n: tags += ["peroxide","acne"]
    if any(k in n for k in ["octinoxate","avobenzone","oxybenzone","ethylhexyl methoxycinnamate","ehmc"]): tags += ["uv_filter"]
    if "phenoxyethanol" in n: tags += ["preservative"]
    # de-dup while preserving order
    seen = set(); uniq = []
    for t in tags:
        if t not in seen:
            uniq.append(t); seen.add(t)
    return uniq

# ---- canonicalization -------------------------------------------------------
def _choices() -> List[str]:
    return list(_ALIAS_MAP.keys())

def canonicalize_one(raw_name: str, threshold: float = 0.78) -> Dict:
    """
    Fuzzy match against alias_map. If no good match, return Title Case of raw.
    Returns: {raw, canonical, tags[], match_score}
    """
    raw = (raw_name or "").strip()
    if not raw:
        return {"raw": raw_name, "canonical": None, "tags": [], "match_score": None}

    # exact/alias hit
    lower = raw.lower()
    if lower in _ALIAS_MAP:
        rec = _ALIAS_MAP[lower]
        tags = list(rec.get("tags", []))
        # heuristic hazard tags from canonical
        tags = list(dict.fromkeys(tags + _hazard_tags_for_name(rec.get("canonical", ""))))
        return {"raw": raw, "canonical": rec.get("canonical"), "tags": tags, "match_score": 1.0}

    # fuzzy
    if _ALIAS_MAP:
        best, score, _ = process.extractOne(lower, _choices(), scorer=fuzz.token_set_ratio)
        conf = float(score) / 100.0
        if conf >= threshold:
            rec = _ALIAS_MAP.get(best, {})
            tags = list(rec.get("tags", []))
            tags = list(dict.fromkeys(tags + _hazard_tags_for_name(rec.get("canonical", ""))))
            return {"raw": raw, "canonical": rec.get("canonical") or raw.title(), "tags": tags, "match_score": round(conf, 3)}

    # fallback: heuristics only
    cano = raw.title()
    tags = _hazard_tags_for_name(cano)
    return {"raw": raw, "canonical": cano, "tags": tags, "match_score": 0.5 if tags else 0.0}

def canonicalize_all(names: List[str], threshold: float = 0.78) -> List[Dict]:
    return [canonicalize_one(n, threshold=threshold) for n in names]

def parse_and_canonicalize(text: str, threshold: float = 0.78) -> List[Dict]:
    return canonicalize_all(tokenize_ingredients(text), threshold=threshold)
