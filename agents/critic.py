# agents/critic.py
from __future__ import annotations
from typing import Dict, Any, List
from services.ai_service import chat_json

RUBRIC = """
Evaluate the provided answer JSON given the ingredients and evidence.

Scoring (0..1):
- Grounding & Citations (40%): Uses evidence when making claims; no fabricated citations.
- Correctness (30%): Risk levels and rationales are reasonable; uncertainty where evidence is weak.
- Coverage (20%): Addresses the main ingredients; highlights high-risk ones.
- Clarity (10%): Explanations are concise and structured.

Return ONLY JSON: {"score": 0..1, "reasons": ["..."]}.
Be strict: penalize hallucinations, missing uncertainty, or schema drift.
"""

def critique(ingredients_text: str, answer_json: Dict[str, Any], evidence: List[dict] | None = None) -> Dict[str, Any]:
    evidence = evidence or []
    messages = [
        {"role": "system", "content": "You evaluate cosmetics safety analyses with rigor."},
        {"role": "user", "content": f"INGREDIENTS:\n{ingredients_text}"},
        {"role": "user", "content": f"EVIDENCE:\n{evidence}"},
        {"role": "user", "content": f"ANSWER_JSON:\n{answer_json}"},
        {"role": "system", "content": RUBRIC},
        {"role": "system", "content": "Return ONLY strict JSON. No prose, no code fences."},
    ]
    return chat_json(messages)
