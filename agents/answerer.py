# agents/answerer.py
from __future__ import annotations
from typing import Dict, Any, List
from services.ai_service import chat_json

SYSTEM = (
    "You are a cosmetics safety assistant. Be cautious, evidence-grounded, and concise. "
    "Use only the provided evidence for citations; if unsure, say so. "
    "Follow the schema exactly."
)

SCHEMA_INSTRUCTIONS = """
Return ONLY valid JSON with keys:
- "ingredients": array of objects with keys {"raw": str, "canonical": str?, "tags": str[], "match_score": float?}
- "safety": {"overall_score": int (0..100), "risk_buckets": {"irritation": one of ["low","medium","high","unknown"], "acne": same, "pregnancy": same}}
- "explanations": array of {"ingredient": str, "rationale": str, "citations": str[]}
- "confidence": float (0..1)

Rules:
- Do not fabricate citations. Only cite items that appear in EVIDENCE (use the exact citation string).
- If no evidence supports a claim, include an explanation but leave citations[] empty and lower confidence.
- Keep rationales 1–2 sentences each.
- Prefer INCI canonical names when obvious.
"""

def _evidence_block(evidence: List[dict]) -> str:
    if not evidence:
        return "No external evidence available."
    lines = []
    for e in evidence:
        snippet = (e.get("snippet") or "")[:400]
        citation = e.get("citation") or ""
        score = e.get("score", 0.0)
        lines.append(f"- {snippet} [cite: {citation} | score={score:.2f}]")
    return "\n".join(lines)

def answer(ingredients_text: str, evidence: List[dict] | None = None) -> Dict[str, Any]:
    evidence = evidence or []
    user = (
        "INGREDIENTS:\n"
        f"{ingredients_text}\n\n"
        "EVIDENCE (authoritative snippets with citations):\n"
        f"{_evidence_block(evidence)}\n\n"
        f"{SCHEMA_INSTRUCTIONS}"
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "system", "content": "Return ONLY strict JSON. No prose, no code fences."},
    ]
    return chat_json(messages)
