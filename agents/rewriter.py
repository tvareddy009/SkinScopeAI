"""
Query Rewriter Agent

Improves ingredient queries by adding INCI standardized names, synonyms,
and chemical context to enhance retrieval effectiveness. Expands queries
based on critic feedback to get better evidence from the knowledge base.
"""

import logging
import json
from typing import Dict, List, Any
from services.ai_service import AIService
from services.ingredient_service import IngredientService

logger = logging.getLogger(__name__)

class QueryRewriter:
    """
    Rewrites and expands queries to improve retrieval quality.
    Adds INCI names, chemical synonyms, and relevant context terms
    based on critic feedback and ingredient knowledge.
    """
    
    def __init__(self):
        self.ai_service = AIService()
        self.ingredient_service = IngredientService()
    
    def rewrite_query(
        self, 
        original_query: str,
        critic_feedback: Dict[str, Any],
        request_id: str,
        iteration_count: int = 1
    ) -> str:
        """
        Rewrite the query to improve retrieval effectiveness.
        
        Args:
            original_query: Original ingredient text
            critic_feedback: Feedback from critic evaluation
            request_id: Request identifier for tracing
            iteration_count: Current iteration number
        
        Returns:
            Rewritten and expanded query string
        """
        try:
            # Extract improvement suggestions
            missing_aspects = critic_feedback.get('missing_aspects', [])
            rewrite_reasons = critic_feedback.get('rewrite_reasons', [])
            weaknesses = critic_feedback.get('weaknesses', [])
            
            # Parse ingredients for context
            parsed_ingredients = self.ingredient_service.parse_ingredients(original_query)
            canonicalized = self.ingredient_service.canonicalize_ingredients(parsed_ingredients)
            
            # Build rewrite prompt
            prompt = self._build_rewrite_prompt(
                original_query,
                canonicalized,
                missing_aspects,
                rewrite_reasons,
                weaknesses,
                iteration_count
            )
            
            # Get rewritten query
            response = self.ai_service.chat_completion(
                messages=[
                    {
                        "role": "system", 
                        "content": self._get_rewriter_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                response_format={"type": "json_object"},
                request_id=f"{request_id}_rewrite_{iteration_count}"
            )
            
            # Parse response
            rewrite_data = json.loads(response)
            expanded_query = rewrite_data.get('expanded_query', original_query)
            
            logger.info(f"Query rewritten (iteration {iteration_count}): {len(original_query)} -> {len(expanded_query)} chars")
            
            return expanded_query
            
        except Exception as e:
            logger.error(f"Query rewrite error for request {request_id}: {str(e)}")
            # Fallback: add basic INCI terms
            return self._simple_query_expansion(original_query)
    
    def _get_rewriter_system_prompt(self) -> str:
        """System prompt for query rewriting."""
        return """You are an expert at expanding cosmetic ingredient queries to improve scientific literature retrieval.

Your task is to rewrite ingredient lists to include:
1. INCI standardized names
2. Chemical synonyms and common names
3. Relevant safety and research keywords
4. Chemical class and function terms

The goal is to retrieve more comprehensive scientific evidence for ingredient analysis.

Always preserve the original ingredient information while adding helpful expansion terms."""
    
    def _build_rewrite_prompt(
        self,
        original_query: str,
        canonicalized_ingredients: List[Dict],
        missing_aspects: List[str],
        rewrite_reasons: List[str],
        weaknesses: List[str],
        iteration_count: int
    ) -> str:
        """Build the query rewriting prompt."""
        
        ingredient_context = "\n".join([
            f"- {ing['original']} → {ing['canonical']} (INCI: {ing['inci']}, Tags: {', '.join(ing.get('tags', []))})"
            for ing in canonicalized_ingredients
        ])
        
        return f"""Rewrite this cosmetic ingredient query to improve scientific literature retrieval:

ORIGINAL QUERY:
{original_query}

PARSED INGREDIENTS:
{ingredient_context}

ITERATION: {iteration_count}

CRITIC FEEDBACK:
Missing Aspects: {missing_aspects}
Rewrite Reasons: {rewrite_reasons}  
Weaknesses: {weaknesses}

Expand the query by adding:
1. INCI standardized names for each ingredient
2. Chemical synonyms and alternative names
3. Safety-related keywords (irritant, sensitizer, comedogenic, etc.)
4. Chemical class terms (surfactant, preservative, emollient, etc.)
5. Research context terms (dermatology, toxicology, cosmetic safety)

Respond in JSON format:
{{
    "expanded_query": "enhanced query with INCI names, synonyms, and safety keywords",
    "added_terms": ["list of specific terms added"],
    "reasoning": "explanation of expansion strategy",
    "target_aspects": ["aspects this expansion should help retrieve"]
}}

Focus on terms that will help retrieve relevant safety studies and ingredient research."""
    
    def _simple_query_expansion(self, original_query: str) -> str:
        """Simple fallback query expansion with basic INCI terms."""
        try:
            parsed = self.ingredient_service.parse_ingredients(original_query)
            canonicalized = self.ingredient_service.canonicalize_ingredients(parsed)
            
            # Add INCI names and basic safety terms
            inci_terms = [ing['inci'] for ing in canonicalized if ing['inci']]
            safety_terms = ['safety', 'dermatology', 'cosmetic', 'skin irritation', 'sensitization']
            
            expanded = f"{original_query} {' '.join(inci_terms)} {' '.join(safety_terms)}"
            return expanded
            
        except Exception as e:
            logger.error(f"Simple expansion failed: {str(e)}")
            return f"{original_query} cosmetic safety dermatology INCI ingredients"
    
    def should_rewrite(self, critic_feedback: Dict[str, Any]) -> bool:
        """Determine if query should be rewritten based on critic feedback."""
        return critic_feedback.get('should_rewrite_query', False)
    
    def get_expansion_strategy(
        self, 
        missing_aspects: List[str], 
        weaknesses: List[str]
    ) -> Dict[str, List[str]]:
        """
        Determine expansion strategy based on identified gaps.
        
        Args:
            missing_aspects: Aspects missing from analysis
            weaknesses: Identified weaknesses in analysis
        
        Returns:
            Dictionary mapping expansion categories to terms
        """
        strategy = {
            'inci_terms': [],
            'safety_terms': [],
            'chemical_terms': [],
            'research_terms': []
        }
        
        # Safety-focused expansion
        safety_keywords = ['safety', 'irritation', 'sensitization', 'dermatology', 'toxicology']
        if any('safety' in aspect.lower() for aspect in missing_aspects):
            strategy['safety_terms'].extend(safety_keywords)
        
        # Chemical property expansion  
        chemical_keywords = ['chemical properties', 'molecular structure', 'mechanism', 'bioavailability']
        if any('chemical' in aspect.lower() for aspect in missing_aspects):
            strategy['chemical_terms'].extend(chemical_keywords)
        
        # Research context expansion
        research_keywords = ['clinical study', 'research', 'evidence', 'study', 'trial']
        if any('evidence' in weakness.lower() for weakness in weaknesses):
            strategy['research_terms'].extend(research_keywords)
        
        return strategy
