# agents/rewriter.py
from __future__ import annotations
from typing import Dict, Any
from services.ai_service import chat

PROMPT = """
Rewrite the ingredient query to improve retrieval:
- Expand ambiguous names to INCI if obvious (e.g., 'SLES' -> 'Sodium Laureth Sulfate').
- Add common synonyms (e.g., 'Fragrance' ~ 'Parfum').
- Remove marketing fluff or non-ingredients.
- Keep a comma-separated list only.

Return ONLY the improved list as plain text (no JSON, no extra text).
"""

def rewrite(ingredients_text: str, last_answer: Dict[str, Any], last_score: float) -> str:
    messages = [
        {"role": "system", "content": "You are a retrieval-oriented query rewriter for cosmetic ingredients."},
        {"role": "user", "content": f"Original query:\n{ingredients_text}"},
        {"role": "user", "content": f"Last score: {last_score}\nLast answer (truncated):\n{str(last_answer)[:600]}"},
        {"role": "system", "content": PROMPT},
    ]
    return chat(messages, temperature=0.0)
