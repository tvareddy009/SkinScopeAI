"""
Pydantic Schemas

Defines structured data models for all API inputs and outputs.
Ensures type safety and validation for ingredient analysis responses,
citations, safety assessments, and agentic workflow data.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, validator
from enum import Enum

class SafetyRating(str, Enum):
    """Safety rating enumeration."""
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    AVOID = "AVOID"
    UNKNOWN = "UNKNOWN"

class InteractionType(str, Enum):
    """Ingredient interaction type enumeration."""
    SYNERGISTIC = "synergistic"
    ANTAGONISTIC = "antagonistic"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"

class Citation(BaseModel):
    """Citation information for evidence sources."""
    id: str = Field(..., description="Unique identifier for the source")
    title: str = Field(..., description="Title of the research or document")
    relevance: str = Field(..., description="How this source supports the analysis")
    url: Optional[str] = Field(None, description="URL to the source if available")
    authors: Optional[str] = Field(None, description="Authors of the source")
    publication_year: Optional[int] = Field(None, description="Year of publication")

class SafetyAssessment(BaseModel):
    """Safety assessment for an individual ingredient."""
    rating: SafetyRating = Field(..., description="Overall safety rating")
    concerns: List[str] = Field(default_factory=list, description="List of safety concerns")
    benefits: List[str] = Field(default_factory=list, description="List of benefits")
    notes: str = Field(default="", description="Detailed safety notes and explanations")
    
    @validator('concerns', 'benefits')
    def validate_lists(cls, v):
        """Ensure lists contain only non-empty strings."""
        return [item.strip() for item in v if item and item.strip()]

class IngredientInfo(BaseModel):
    """Information about a single ingredient."""
    name: str = Field(..., description="Common/trade name of the ingredient")
    inci_name: str = Field(..., description="INCI standardized name")
    purpose: str = Field(default="", description="Function/purpose in the formula")
    safety: SafetyAssessment = Field(..., description="Safety assessment details")
    citation_ids: List[str] = Field(default_factory=list, description="Referenced citation IDs")
    
    @validator('name', 'inci_name')
    def validate_names(cls, v):
        """Ensure names are non-empty."""
        if not v or not v.strip():
            raise ValueError("Ingredient names cannot be empty")
        return v.strip()

class IngredientInteraction(BaseModel):
    """Interaction between ingredients."""
    ingredients: List[str] = Field(..., description="Names of interacting ingredients")
    type: InteractionType = Field(..., description="Type of interaction")
    description: str = Field(..., description="Description of the interaction")
    recommendation: str = Field(default="", description="Usage recommendation")
    
    @validator('ingredients')
    def validate_ingredients(cls, v):
        """Ensure at least two ingredients for interaction."""
        if len(v) < 2:
            raise ValueError("Interaction must involve at least two ingredients")
        return v

class SkinTypeRecommendations(BaseModel):
    """Recommendations for different skin types."""
    sensitive: str = Field(default="", description="Recommendation for sensitive skin")
    oily: str = Field(default="", description="Recommendation for oily skin")
    dry: str = Field(default="", description="Recommendation for dry skin")
    combination: str = Field(default="", description="Recommendation for combination skin")
    acne_prone: str = Field(default="", description="Recommendation for acne-prone skin")

class ProductRecommendations(BaseModel):
    """Overall product recommendations."""
    skin_types: SkinTypeRecommendations = Field(default_factory=SkinTypeRecommendations)
    usage_notes: str = Field(default="", description="General usage guidance")
    alternatives: str = Field(default="", description="Suggested alternatives if concerns exist")
    patch_test: bool = Field(default=True, description="Whether patch testing is recommended")

class IngredientAnalysis(BaseModel):
    """Complete ingredient analysis response."""
    overall_safety_rating: SafetyRating = Field(..., description="Overall product safety rating")
    overall_assessment: str = Field(..., description="Summary of overall safety assessment")
    ingredients: List[IngredientInfo] = Field(..., description="Individual ingredient analyses")
    interactions: List[IngredientInteraction] = Field(default_factory=list, description="Ingredient interactions")
    recommendations: ProductRecommendations = Field(default_factory=ProductRecommendations)
    citations: List[Citation] = Field(default_factory=list, description="Evidence citations")
    
    # Metadata
    evidence_count: int = Field(default=0, description="Number of evidence sources used")
    processed_ingredient_count: int = Field(default=0, description="Number of ingredients processed")
    analysis_timestamp: Optional[float] = Field(None, description="Timestamp of analysis")
    confidence_score: Optional[float] = Field(None, description="Overall confidence in analysis")
    
    @validator('ingredients')
    def validate_ingredients_not_empty(cls, v):
        """Ensure at least one ingredient is analyzed."""
        if not v:
            raise ValueError("Analysis must include at least one ingredient")
        return v
    
    @validator('confidence_score')
    def validate_confidence_score(cls, v):
        """Ensure confidence score is between 0 and 1."""
        if v is not None and (v < 0 or v > 1):
            raise ValueError("Confidence score must be between 0 and 1")
        return v

class OCRResult(BaseModel):
    """OCR processing result."""
    text: str = Field(..., description="Extracted text content")
    confidence: float = Field(..., description="Overall confidence score")
    language: str = Field(default="en", description="Detected language")
    processing_time: float = Field(..., description="Processing time in seconds")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        """Ensure confidence is between 0 and 1."""
        if v < 0 or v > 1:
            raise ValueError("Confidence must be between 0 and 1")
        return v

class RetrievalResult(BaseModel):
    """Search/retrieval result."""
    id: str = Field(..., description="Unique document identifier")
    title: str = Field(..., description="Document title")
    content: str = Field(..., description="Document content/excerpt")
    score: float = Field(..., description="Relevance score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @validator('score')
    def validate_score(cls, v):
        """Ensure score is non-negative."""
        if v < 0:
            raise ValueError("Score must be non-negative")
        return v

class CriticFeedback(BaseModel):
    """Feedback from the critic agent."""
    overall_score: float = Field(..., description="Overall quality score (0-1)")
    grounding_score: float = Field(..., description="Evidence grounding score")
    completeness_score: float = Field(..., description="Analysis completeness score")
    accuracy_score: float = Field(..., description="Assessment accuracy score")
    citation_score: float = Field(..., description="Citation quality score")
    
    strengths: List[str] = Field(default_factory=list, description="Analysis strengths")
    weaknesses: List[str] = Field(default_factory=list, description="Analysis weaknesses")
    improvement_suggestions: List[str] = Field(default_factory=list, description="Improvement suggestions")
    missing_aspects: List[str] = Field(default_factory=list, description="Missing analysis aspects")
    
    should_rewrite_query: bool = Field(default=False, description="Whether to rewrite the query")
    rewrite_reasons: List[str] = Field(default_factory=list, description="Reasons for query rewriting")
    
    @validator('overall_score', 'grounding_score', 'completeness_score', 'accuracy_score', 'citation_score')
    def validate_scores(cls, v):
        """Ensure all scores are between 0 and 1."""
        if v < 0 or v > 1:
            raise ValueError("Scores must be between 0 and 1")
        return v

class AgenticIteration(BaseModel):
    """Single iteration in the agentic workflow."""
    iteration: int = Field(..., description="Iteration number")
    query: str = Field(..., description="Query used for this iteration")
    evidence_count: int = Field(..., description="Number of evidence sources retrieved")
    analysis: IngredientAnalysis = Field(..., description="Generated analysis")
    feedback: CriticFeedback = Field(..., description="Critic feedback")
    duration: float = Field(..., description="Iteration duration in seconds")

class AgenticWorkflowResult(BaseModel):
    """Complete agentic workflow result."""
    request_id: str = Field(..., description="Unique request identifier")
    final_analysis: IngredientAnalysis = Field(..., description="Final analysis result")
    iterations: List[AgenticIteration] = Field(..., description="All workflow iterations")
    total_duration: float = Field(..., description="Total workflow duration")
    final_score: float = Field(..., description="Final quality score")
    stop_reason: str = Field(..., description="Reason for workflow termination")
    
    @validator('final_score')
    def validate_final_score(cls, v):
        """Ensure final score is between 0 and 1."""
        if v < 0 or v > 1:
            raise ValueError("Final score must be between 0 and 1")
        return v

# Response models for API endpoints
class AnalysisRequest(BaseModel):
    """Request for ingredient analysis."""
    text: str = Field(..., description="Ingredient list text to analyze")
    agentic: bool = Field(default=False, description="Whether to use agentic workflow")
    max_iterations: Optional[int] = Field(None, description="Maximum iterations for agentic mode")
    
    @validator('text')
    def validate_text(cls, v):
        """Ensure text is non-empty."""
        if not v or not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()

class UploadResponse(BaseModel):
    """Response for file upload."""
    request_id: str = Field(..., description="Unique request identifier")
    text: str = Field(..., description="Extracted text")
    status: str = Field(..., description="Processing status")
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    timestamp: str = Field(..., description="Current timestamp")
    version: str = Field(..., description="Application version")
    components: Dict[str, str] = Field(default_factory=dict, description="Component health status")

class ErrorResponse(BaseModel):
    """Error response."""
    error: str = Field(..., description="Error message")
    request_id: Optional[str] = Field(None, description="Request identifier if available")
    timestamp: Optional[str] = Field(None, description="Error timestamp")
