# services/ai_service.py
"""
Thin OpenAI wrapper with:
- chat(): regular completion
- chat_json(): asks the model for JSON and parses robustly
Relies on env: OPENAI_API_KEY, optional OPENAI_MODEL (default: gpt-4o-mini)
"""

from __future__ import annotations
import os, json, re
from typing import List, Dict, Any, Optional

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
    return resp.choices[0].message.content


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
