"""
Ingredient Answerer Agent

Composes comprehensive ingredient analyses with citations from retrieved evidence.
Generates structured JSON responses with safety assessments, compatibility warnings,
and detailed explanations backed by scientific literature.
"""

import logging
import json
from typing import Dict, List, Any, Optional
from services.ai_service import AIService
from services.schemas import IngredientAnalysis, IngredientInfo, SafetyAssessment, Citation
from services.ingredient_service import IngredientService

logger = logging.getLogger(__name__)

class IngredientAnswerer:
    """
    Generates comprehensive ingredient analyses with proper citations.
    Combines retrieved evidence with AI reasoning to produce detailed,
    scientifically-grounded safety assessments.
    """
    
    def __init__(self):
        self.ai_service = AIService()
        self.ingredient_service = IngredientService()
    
    def analyze_ingredients(
        self, 
        ingredient_text: str, 
        retrieved_evidence: List[Dict], 
        request_id: str
    ) -> IngredientAnalysis:
        """
        Generate comprehensive ingredient analysis with citations.
        
        Args:
            ingredient_text: Raw ingredient list text
            retrieved_evidence: List of retrieved document chunks with metadata
            request_id: Unique request identifier for tracing
        
        Returns:
            IngredientAnalysis: Structured analysis with safety assessments
        """
        try:
            # Parse and canonicalize ingredients
            parsed_ingredients = self.ingredient_service.parse_ingredients(ingredient_text)
            canonicalized = self.ingredient_service.canonicalize_ingredients(parsed_ingredients)
            
            # Build evidence context for AI
            evidence_context = self._build_evidence_context(retrieved_evidence)
            
            # Generate analysis prompt
            prompt = self._build_analysis_prompt(
                canonicalized, 
                evidence_context, 
                ingredient_text
            )
            
            # Get AI response
            response = self.ai_service.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                response_format={"type": "json_object"},
                request_id=request_id
            )
            
            # Parse and validate response
            analysis_data = json.loads(response)
            
            # Convert to structured format
            return self._parse_analysis_response(
                analysis_data, 
                canonicalized, 
                retrieved_evidence
            )
            
        except Exception as e:
            logger.error(f"Analysis error for request {request_id}: {str(e)}")
            raise Exception(f"Failed to analyze ingredients: {str(e)}")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for ingredient analysis."""
        return """You are SkinScope AI, an expert cosmetic chemist and dermatologist specializing in skincare ingredient analysis. 

Your task is to analyze ingredient lists for:
1. Individual ingredient safety and potential hazards
2. Ingredient interactions and compatibility
3. Skin type suitability and recommendations
4. Regulatory compliance and INCI standardization

Always provide:
- Evidence-based assessments citing specific research
- Clear safety ratings (SAFE, CAUTION, AVOID)
- Detailed explanations for any concerns
- Practical recommendations for consumers

Respond in valid JSON format matching the required schema."""
    
    def _build_analysis_prompt(
        self, 
        canonicalized_ingredients: List[Dict], 
        evidence_context: str,
        original_text: str
    ) -> str:
        """Build the analysis prompt with ingredients and evidence."""
        
        ingredient_list = "\n".join([
            f"- {ing['original']} → {ing['canonical']} (INCI: {ing['inci']})"
            for ing in canonicalized_ingredients
        ])
        
        return f"""Analyze this skincare product ingredient list:

ORIGINAL TEXT:
{original_text}

PARSED INGREDIENTS:
{ingredient_list}

SCIENTIFIC EVIDENCE:
{evidence_context}

Provide a comprehensive analysis in JSON format with:
{{
    "overall_safety_rating": "SAFE|CAUTION|AVOID",
    "overall_assessment": "Brief overall safety summary",
    "ingredients": [
        {{
            "name": "ingredient name",
            "inci_name": "INCI standardized name",
            "safety_rating": "SAFE|CAUTION|AVOID", 
            "purpose": "function in formula",
            "safety_notes": "detailed safety assessment",
            "concerns": ["list of specific concerns"],
            "benefits": ["list of benefits"],
            "citation_ids": ["relevant_evidence_ids"]
        }}
    ],
    "interactions": [
        {{
            "ingredients": ["ingredient1", "ingredient2"],
            "type": "synergistic|antagonistic|neutral",
            "description": "interaction details",
            "recommendation": "usage guidance"
        }}
    ],
    "recommendations": {{
        "skin_types": {{
            "sensitive": "recommendation",
            "oily": "recommendation", 
            "dry": "recommendation",
            "combination": "recommendation"
        }},
        "usage_notes": "general usage guidance",
        "alternatives": "suggested alternatives if concerns exist"
    }},
    "citations": [
        {{
            "id": "evidence_id",
            "title": "research title",
            "relevance": "how this supports the analysis"
        }}
    ]
}}

Base your analysis strictly on the provided evidence. If evidence is insufficient for a claim, state this clearly."""
    
    def _build_evidence_context(self, evidence: List[Dict]) -> str:
        """Build formatted evidence context for the prompt."""
        if not evidence:
            return "No specific research evidence retrieved for these ingredients."
        
        context_parts = []
        for i, doc in enumerate(evidence):
            context_parts.append(f"""
EVIDENCE {i+1} (ID: {doc.get('id', f'doc_{i}')})
Title: {doc.get('title', 'Unknown')}
Content: {doc.get('content', doc.get('text', ''))}
Relevance Score: {doc.get('score', 'N/A')}
---""")
        
        return "\n".join(context_parts)
    
    def _parse_analysis_response(
        self, 
        analysis_data: Dict, 
        canonicalized_ingredients: List[Dict],
        evidence: List[Dict]
    ) -> IngredientAnalysis:
        """Convert AI response to structured IngredientAnalysis object."""
        
        # Parse individual ingredients
        ingredient_infos = []
        for ing_data in analysis_data.get('ingredients', []):
            # Find matching canonicalized ingredient
            canonical_ing = next(
                (ing for ing in canonicalized_ingredients 
                 if ing['canonical'].lower() in ing_data.get('name', '').lower()),
                canonicalized_ingredients[0] if canonicalized_ingredients else {}
            )
            
            safety_assessment = SafetyAssessment(
                rating=ing_data.get('safety_rating', 'UNKNOWN'),
                concerns=ing_data.get('concerns', []),
                benefits=ing_data.get('benefits', []),
                notes=ing_data.get('safety_notes', '')
            )
            
            ingredient_info = IngredientInfo(
                name=ing_data.get('name', ''),
                inci_name=ing_data.get('inci_name', canonical_ing.get('inci', '')),
                purpose=ing_data.get('purpose', ''),
                safety=safety_assessment,
                citation_ids=ing_data.get('citation_ids', [])
            )
            ingredient_infos.append(ingredient_info)
        
        # Parse citations
        citations = []
        for cite_data in analysis_data.get('citations', []):
            citation = Citation(
                id=cite_data.get('id', ''),
                title=cite_data.get('title', ''),
                relevance=cite_data.get('relevance', '')
            )
            citations.append(citation)
        
        # Create full analysis
        analysis = IngredientAnalysis(
            overall_safety_rating=analysis_data.get('overall_safety_rating', 'UNKNOWN'),
            overall_assessment=analysis_data.get('overall_assessment', ''),
            ingredients=ingredient_infos,
            interactions=analysis_data.get('interactions', []),
            recommendations=analysis_data.get('recommendations', {}),
            citations=citations,
            evidence_count=len(evidence),
            processed_ingredient_count=len(ingredient_infos)
        )
        
        return analysis
