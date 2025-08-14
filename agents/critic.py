"""
Analysis Critic Agent

Evaluates the quality and grounding of ingredient analyses.
Provides scoring (0-1) and detailed feedback on response completeness,
accuracy, and citation quality to guide the agentic improvement loop.
"""

import logging
import json
from typing import Dict, List, Any, Tuple
from services.ai_service import AIService
from services.schemas import IngredientAnalysis

logger = logging.getLogger(__name__)

class AnalysisCritic:
    """
    Evaluates analysis quality across multiple dimensions:
    - Evidence grounding and citation accuracy
    - Completeness of ingredient coverage
    - Safety assessment consistency
    - Overall response quality
    """
    
    def __init__(self):
        self.ai_service = AIService()
    
    def evaluate_analysis(
        self, 
        original_query: str,
        analysis: IngredientAnalysis,
        retrieved_evidence: List[Dict],
        request_id: str
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate analysis quality and provide improvement feedback.
        
        Args:
            original_query: Original ingredient text/query
            analysis: Generated ingredient analysis
            retrieved_evidence: Evidence used in analysis
            request_id: Request identifier for tracing
        
        Returns:
            Tuple of (score, feedback_dict) where score is 0-1
        """
        try:
            # Build evaluation prompt
            prompt = self._build_evaluation_prompt(
                original_query, 
                analysis, 
                retrieved_evidence
            )
            
            # Get critic evaluation
            response = self.ai_service.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": self._get_critic_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                response_format={"type": "json_object"},
                request_id=f"{request_id}_critic"
            )
            
            # Parse evaluation response
            evaluation = json.loads(response)
            
            # Extract score and feedback
            overall_score = evaluation.get('overall_score', 0.0)
            feedback = {
                'score': overall_score,
                'grounding_score': evaluation.get('grounding_score', 0.0),
                'completeness_score': evaluation.get('completeness_score', 0.0),
                'accuracy_score': evaluation.get('accuracy_score', 0.0),
                'citation_score': evaluation.get('citation_score', 0.0),
                'strengths': evaluation.get('strengths', []),
                'weaknesses': evaluation.get('weaknesses', []),
                'improvement_suggestions': evaluation.get('improvement_suggestions', []),
                'missing_aspects': evaluation.get('missing_aspects', []),
                'should_rewrite_query': evaluation.get('should_rewrite_query', False),
                'rewrite_reasons': evaluation.get('rewrite_reasons', [])
            }
            
            return overall_score, feedback
            
        except Exception as e:
            logger.error(f"Critic evaluation error for request {request_id}: {str(e)}")
            # Return low score and error feedback on failure
            return 0.3, {
                'score': 0.3,
                'error': str(e),
                'strengths': [],
                'weaknesses': ['Evaluation failed due to technical error'],
                'improvement_suggestions': ['Retry analysis with simplified query'],
                'missing_aspects': ['Complete evaluation'],
                'should_rewrite_query': True,
                'rewrite_reasons': ['Technical evaluation failure']
            }
    
    def _get_critic_system_prompt(self) -> str:
        """System prompt for the critic agent."""
        return """You are an expert analytical critic specializing in evaluating skincare ingredient analyses. 

Your role is to assess the quality, accuracy, and completeness of ingredient safety analyses across these dimensions:

1. GROUNDING: How well are claims supported by provided evidence?
2. COMPLETENESS: Are all ingredients properly analyzed? Any gaps?
3. ACCURACY: Are safety ratings and assessments scientifically sound?
4. CITATIONS: Are references properly used and relevant?

Provide scores from 0.0 to 1.0 for each dimension and overall.
Be constructive but honest about weaknesses.
Suggest specific improvements for the next iteration."""
    
    def _build_evaluation_prompt(
        self, 
        original_query: str,
        analysis: IngredientAnalysis,
        evidence: List[Dict]
    ) -> str:
        """Build the evaluation prompt with analysis and evidence."""
        
        # Convert analysis to evaluable format
        analysis_summary = {
            'overall_rating': analysis.overall_safety_rating,
            'overall_assessment': analysis.overall_assessment,
            'ingredient_count': len(analysis.ingredients),
            'ingredients_analyzed': [
                {
                    'name': ing.name,
                    'inci': ing.inci_name,
                    'rating': ing.safety.rating,
                    'concerns': ing.safety.concerns,
                    'citations': ing.citation_ids
                }
                for ing in analysis.ingredients
            ],
            'interactions_count': len(analysis.interactions),
            'citations_count': len(analysis.citations),
            'evidence_used': analysis.evidence_count
        }
        
        evidence_summary = [
            {
                'id': doc.get('id', ''),
                'title': doc.get('title', ''),
                'content_length': len(doc.get('content', '')),
                'score': doc.get('score', 0)
            }
            for doc in evidence
        ]
        
        return f"""Evaluate this ingredient analysis for quality and accuracy:

ORIGINAL QUERY:
{original_query}

GENERATED ANALYSIS:
{json.dumps(analysis_summary, indent=2)}

AVAILABLE EVIDENCE:
{json.dumps(evidence_summary, indent=2)}

Provide evaluation in JSON format:
{{
    "overall_score": 0.0-1.0,
    "grounding_score": 0.0-1.0,
    "completeness_score": 0.0-1.0, 
    "accuracy_score": 0.0-1.0,
    "citation_score": 0.0-1.0,
    "strengths": ["list of analysis strengths"],
    "weaknesses": ["list of analysis weaknesses"],
    "improvement_suggestions": ["specific suggestions for next iteration"],
    "missing_aspects": ["aspects not covered but should be"],
    "should_rewrite_query": true/false,
    "rewrite_reasons": ["reasons why query should be rewritten"],
    "detailed_feedback": {{
        "grounding": "assessment of evidence usage",
        "completeness": "assessment of ingredient coverage",
        "accuracy": "assessment of safety ratings",
        "citations": "assessment of reference quality"
    }}
}}

Focus on:
- Are safety ratings justified by evidence?
- Are all ingredients from the original query analyzed?
- Are citations relevant and properly used?
- Are there missing safety considerations?
- Would a rewritten query retrieve better evidence?"""
    
    def meets_quality_threshold(self, score: float, threshold: float = 0.7) -> bool:
        """Check if analysis meets the quality threshold."""
        return score >= threshold
    
    def should_continue_iteration(
        self, 
        score: float, 
        feedback: Dict[str, Any], 
        iteration_count: int,
        max_iterations: int = 3
    ) -> bool:
        """
        Determine if the agentic loop should continue iterating.
        
        Args:
            score: Current analysis quality score
            feedback: Detailed feedback from evaluation
            iteration_count: Current iteration number
            max_iterations: Maximum allowed iterations
        
        Returns:
            Boolean indicating whether to continue
        """
        # Stop if max iterations reached
        if iteration_count >= max_iterations:
            return False
        
        # Stop if quality threshold met
        if self.meets_quality_threshold(score):
            return False
        
        # Continue if there are clear improvement opportunities
        if feedback.get('should_rewrite_query', False):
            return True
        
        # Continue if score is very low (significant improvement possible)
        if score < 0.5:
            return True
        
        # Stop if improvement suggestions are minimal
        if len(feedback.get('improvement_suggestions', [])) < 2:
            return False
        
        return True
