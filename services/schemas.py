# services/schemas.py
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, model_validator

RiskLevel = Literal["low", "medium", "high", "unknown"]

class IngredientItem(BaseModel):
    raw: str = Field(..., description="Raw string as provided by user/OCR")
    canonical: Optional[str] = Field(default=None, description="INCI-standardized name if known")
    tags: List[str] = Field(default_factory=list, description="Category tags e.g., 'sulfate', 'fragrance'")
    match_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Fuzzy match confidence to canonical name"
    )

class SafetyBuckets(BaseModel):
    irritation: RiskLevel = "unknown"
    acne: RiskLevel = "unknown"
    pregnancy: RiskLevel = "unknown"

class Safety(BaseModel):
    overall_score: int = Field(..., ge=0, le=100, description="0-100, higher is safer")
    risk_buckets: SafetyBuckets

class Explanation(BaseModel):
    ingredient: str
    rationale: str
    citations: List[str] = Field(
        default_factory=list,
        description="[""paper.pdf:12"", ...] for evidence-grounded claims"
    )

class EvidenceItem(BaseModel):
    snippet: str = Field(..., description="Short text snippet used as evidence")
    citation: str = Field(..., description="file_or_source:page_or_anchor")
    score: float = Field(..., ge=0.0, description="Retriever/reranker score")

class TraceStep(BaseModel):
    attempt: int
    ingredients_text: str
    critic_score: float = Field(..., ge=0.0, le=1.0)
    reasons: List[str] = Field(default_factory=list)
    evidence_used: int = 0
    route: Optional[Dict[str, Any]] = None  # e.g., {"retriever":"hybrid","top_k":8}

class AnalysisResponse(BaseModel):
    ingredients: List[IngredientItem]
    safety: Safety
    explanations: List[Explanation]
    confidence: float = Field(..., ge=0.0, le=1.0, description="Answer confidence after agentic loop")
    attempts: int = Field(..., ge=1)
    trace: List[TraceStep] = Field(default_factory=list)
    evidence_preview: List[EvidenceItem] = Field(
        default_factory=list, description="Optional: top evidence items for UI preview"
    )

    @model_validator(mode="after")
    def _validate_explanations_have_known_ingredients(self):
        known = {i.canonical or i.raw for i in self.ingredients}
        for exp in self.explanations:
            if exp.ingredient not in known:
                # allow but warn in a soft way by appending a note to rationale
                exp.rationale = f"[uncertain target] {exp.rationale}"
        return self
