from __future__ import annotations
from typing import Dict, Any, List

from agents.answerer import answer
from agents.critic import critique
from agents.rewriter import rewrite
from services.retrieval.retrieval_service import search_evidence

DEFAULT_TOP_K = 8
DEFAULT_THRESHOLD = 0.75
_ALLOWED_RISK = {"low","medium","high","unknown"}

def _clamp_float(x, lo, hi, default):
    try:
        v = float(x)
    except Exception:
        return default
    return max(lo, min(hi, v))

def _sanitize(ans: Dict[str,Any], evidence: List[dict]) -> Dict[str,Any]:
    # ingredients[].match_score in [0,1]; ensure tags is a list
    for item in ans.get("ingredients", []) or []:
        if "match_score" in item and item["match_score"] is not None:
            item["match_score"] = _clamp_float(item["match_score"], 0.0, 1.0, None)
        if not isinstance(item.get("tags"), list):
            item["tags"] = []

    # safety.overall_score 0..100 and risk buckets in allowed set
    saf = ans.get("safety") or {}
    if isinstance(saf, dict):
        saf["overall_score"] = int(_clamp_float(saf.get("overall_score", 0), 0.0, 100.0, 0.0))
        rb = saf.get("risk_buckets") or {}
        if isinstance(rb, dict):
            for k in ("irritation","acne","pregnancy"):
                v = str(rb.get(k, "unknown")).lower()
                rb[k] = v if v in _ALLOWED_RISK else "unknown"
        saf["risk_buckets"] = rb
        ans["safety"] = saf

    # confidence 0..1
    ans["confidence"] = _clamp_float(ans.get("confidence", 0.0), 0.0, 1.0, 0.0)

    # evidence_preview with non-negative scores (should already be 0..1 from reranker)
    preview = []
    for e in (evidence or [])[:5]:
        score = _clamp_float(e.get("score", 0.0), 0.0, 1.0, 0.0)
        preview.append({
            "snippet": (e.get("snippet","") or "")[:280],
            "citation": e.get("citation","") or "",
            "score": score
        })
    ans["evidence_preview"] = preview
    return ans

def analyze_ingredients(
    ingredients_text: str,
    top_k: int = DEFAULT_TOP_K,
    agentic: bool = True,
    max_retries: int = 2,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, Any]:
    trace: List[Dict[str, Any]] = []
    attempts = 1

    # Attempt 1
    evidence = search_evidence(ingredients_text, top_k=top_k)
    ans = answer(ingredients_text, evidence)
    crt = critique(ingredients_text, ans, evidence)
    score = float(crt.get("score", 0.0))
    reasons = crt.get("reasons", []) or []
    trace.append({
        "attempt": attempts,
        "ingredients_text": ingredients_text,
        "critic_score": score,
        "reasons": reasons,
        "evidence_used": len(evidence),
        "route": {"retriever": "hybrid", "top_k": top_k},
    })

    # Self-heal loop
    while agentic and score < threshold and attempts < (max_retries + 1):
        attempts += 1
        improved = rewrite(ingredients_text, ans, score)
        evidence = search_evidence(improved, top_k=top_k)
        ans = answer(improved, evidence)
        crt = critique(improved, ans, evidence)
        score = float(crt.get("score", 0.0))
        reasons = crt.get("reasons", []) or []
        trace.append({
            "attempt": attempts,
            "ingredients_text": improved,
            "critic_score": score,
            "reasons": reasons,
            "evidence_used": len(evidence),
            "route": {"retriever": "hybrid", "top_k": top_k},
        })
        ingredients_text = improved

    ans["attempts"] = attempts
    ans["trace"] = trace
    return _sanitize(ans, evidence)
