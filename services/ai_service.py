# services/ai_service.py
"""
Thin OpenAI wrapper with:
- chat(): regular completion
- chat_json(): asks the model for JSON and parses robustly
Relies on env: OPENAI_API_KEY, optional OPENAI_MODEL (default: gpt-4o-mini)
"""

from __future__ import annotations
import os, json, re
from typing import List, Dict, Any, Optional, Union

from openai import OpenAI

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Create a single client (reads OPENAI_API_KEY from env)
_client: Optional[OpenAI] = None
def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def chat(messages: List[Dict[str, str]], temperature: float = 0.2, model: Optional[str] = None) -> str:
    """
    Basic chat completion. Returns raw text content.
    messages = [{"role":"system","content":"..."}, {"role":"user","content":"..."}]
    """
    client = _get_client()
    resp = client.chat.completions.create(
        model=model or OPENAI_MODEL,
        messages=messages,
        temperature=temperature
    )
    return resp.choices[0].message.content or ""


def _extract_json_block(text: str) -> str:
    """
    Try to pull a JSON object from free-form text:
    - First, direct parse
    - Then, greedy { ... } extraction
    - As a last resort, [] extraction
    Raises ValueError if nothing valid found.
    """
    # direct parse
    try:
        json.loads(text)
        return text
    except Exception:
        pass

    # greedy object
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        candidate = m.group(0)
        if candidate.count("{") == candidate.count("}"):
            return candidate

    # array fallback
    m2 = re.search(r"\[[\s\S]*\]", text)
    if m2:
        candidate = m2.group(0)
        if candidate.count("[") == candidate.count("]"):
            return candidate

    raise ValueError("No valid JSON object/array found in model output.")


def chat_json(messages: List[Dict[str, str]], temperature: float = 0.1, model: Optional[str] = None) -> Any:
    """
    Ask the model to return JSON only; parse and return a Python object.
    If the model returns extra text, we try to extract a JSON block.
    """
    msgs = list(messages) + [
        {"role": "system", "content": "Return ONLY strict JSON. Do not include prose or code fences."}
    ]
    raw = chat(msgs, temperature=temperature, model=model)
    try:
        return json.loads(raw)
    except Exception:
        block = _extract_json_block(raw)
        return json.loads(block)

# --- Optional shim for code that imports a class API ---
class AIService:
    @staticmethod
    def chat(messages, temperature: float = 0.2, model: str | None = None):
        return chat(messages, temperature=temperature, model=model)

    @staticmethod
    def chat_json(messages, temperature: float = 0.1, model: str | None = None):
        return chat_json(messages, temperature=temperature, model=model)


def analyze_ingredient_safety(ingredients_text: str) -> Dict[str, Any]:
    """
    Analyze safety of skincare ingredients using AI.
    Returns structured analysis with safety scores and recommendations.
    """
    if not ingredients_text or not ingredients_text.strip():
        return {
            "error": "No ingredients provided for analysis",
            "overall_safety": 0,
            "ingredients": []
        }
    
    # Parse ingredients list
    ingredient_list = [ing.strip().title() for ing in ingredients_text.split(',') if ing.strip()]
    
    # Create analysis prompt
    messages = [
        {
            "role": "system",
            "content": """You are a skincare ingredient safety expert. Analyze the provided ingredients and return a JSON response with safety scores and explanations.

For each ingredient, provide:
- name: cleaned ingredient name
- safety_score: integer 1-10 (1=dangerous, 10=very safe)
- safety_level: "Safe", "Caution", or "Avoid"
- explanation: brief safety summary
- concerns: list of potential issues (empty if none)
- benefits: list of positive effects (empty if none)

Also provide an overall_safety score (1-10) and summary recommendation."""
        },
        {
            "role": "user", 
            "content": f"Analyze these skincare ingredients for safety: {', '.join(ingredient_list)}"
        }
    ]
    
    try:
        result = chat_json(messages, temperature=0.1)
        
        # Ensure proper structure
        if not isinstance(result, dict):
            result = {"error": "Invalid response format"}
        
        # Add overall safety calculation if missing
        if "overall_safety" not in result and "ingredients" in result:
            scores = [ing.get("safety_score", 5) for ing in result["ingredients"] if isinstance(ing, dict)]
            result["overall_safety"] = sum(scores) // len(scores) if scores else 5
        
        # Add safety level based on overall score
        overall_score = result.get("overall_safety", 5)
        if isinstance(overall_score, (int, float)) and overall_score >= 8:
            result["overall_level"] = "Safe"
        elif isinstance(overall_score, (int, float)) and overall_score >= 6:
            result["overall_level"] = "Caution" 
        else:
            result["overall_level"] = "Avoid"
            
        return result
        
    except Exception as e:
        print(f"AI Safety Analysis Error: {e}")
        return {
            "error": f"Analysis failed: {str(e)}",
            "overall_safety": 5,
            "overall_level": "Unknown",
            "ingredients": [{"name": ing, "safety_score": 5, "safety_level": "Unknown", "explanation": "Analysis unavailable"} for ing in ingredient_list]
        }
