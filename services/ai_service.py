"""
AI Service

OpenAI integration for SkinScope AI with JSON-safe chat completions,
error handling, and request tracking. Provides structured API access
for all LLM interactions in the agentic workflow.
"""

import logging
import json
import time
from typing import Dict, List, Any, Optional
from openai import OpenAI
from .config import Config
from .metrics import MetricsService

logger = logging.getLogger(__name__)

class AIService:
    """
    OpenAI API service with structured response handling and metrics tracking.
    Provides JSON-safe completions with retry logic and error handling.
    """
    
    def __init__(self):
        self.config = Config()
        self.metrics = MetricsService()
        
        # Initialize OpenAI client
        api_key = self.config.get('OPENAI_API_KEY')
        if not api_key:
            logger.error("OPENAI_API_KEY not provided")
            raise ValueError("OpenAI API key is required")
        
        self.client = OpenAI(api_key=api_key)
        
        # Configuration
        self.model = self.config.get('OPENAI_MODEL', 'gpt-4o')  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024. do not change this unless explicitly requested by the user
        self.max_tokens = self.config.get('OPENAI_MAX_TOKENS', 4000)
        self.temperature = self.config.get('OPENAI_TEMPERATURE', 0.1)
        
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, str]] = None,
        request_id: Optional[str] = None,
        max_retries: int = 3
    ) -> str:
        """
        Generate chat completion with structured response handling.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            response_format: Optional response format (e.g., {"type": "json_object"})
            request_id: Optional request identifier for tracking
            max_retries: Maximum number of retry attempts
        
        Returns:
            Response content string
        """
        start_time = time.time()
        
        for attempt in range(max_retries + 1):
            try:
                # Prepare request parameters
                params = {
                    'model': self.model,
                    'messages': messages,
                    'max_tokens': self.max_tokens,
                    'temperature': self.temperature,
                }
                
                # Add response format if specified
                if response_format:
                    params['response_format'] = response_format
                
                # Make API call
                response = self.client.chat.completions.create(**params)
                
                # Extract content
                content = response.choices[0].message.content
                
                # Validate JSON if json_object format requested
                if response_format and response_format.get('type') == 'json_object':
                    try:
                        json.loads(content)  # Validate JSON
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON response (attempt {attempt + 1}): {content[:100]}...")
                        if attempt < max_retries:
                            continue
                        raise ValueError("AI returned invalid JSON format")
                
                # Record success metrics
                duration = time.time() - start_time
                self.metrics.record_request_duration('ai_completion', duration)
                self.metrics.increment_request_counter('ai_completion', 'success')
                
                logger.debug(f"AI completion successful (request_id: {request_id}, duration: {duration:.2f}s)")
                return content
                
            except Exception as e:
                logger.error(f"AI completion error (attempt {attempt + 1}): {str(e)}")
                
                # If this is the last attempt, record failure and raise
                if attempt == max_retries:
                    self.metrics.increment_request_counter('ai_completion', 'error')
                    raise Exception(f"AI completion failed after {max_retries + 1} attempts: {str(e)}")
                
                # Wait before retry (exponential backoff)
                wait_time = 2 ** attempt
                logger.info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
        
        # This should never be reached
        raise Exception("Unexpected error in AI completion")
    
    def analyze_ingredient_safety(
        self, 
        ingredient_name: str, 
        evidence_context: str,
        request_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze safety of a specific ingredient with evidence context.
        
        Args:
            ingredient_name: Name of the ingredient to analyze
            evidence_context: Scientific evidence context
            request_id: Optional request identifier
        
        Returns:
            Dictionary with safety analysis
        """
        system_prompt = """You are an expert cosmetic chemist and dermatologist. Analyze the safety of the given cosmetic ingredient based on the provided scientific evidence.

Provide your analysis in JSON format with:
- safety_rating: "SAFE", "CAUTION", or "AVOID"
- concerns: list of specific safety concerns
- benefits: list of benefits or positive aspects
- notes: detailed explanation of your assessment
- confidence: confidence level (0.0 to 1.0)

Base your assessment strictly on the provided evidence."""

        user_prompt = f"""Analyze the safety of this cosmetic ingredient: {ingredient_name}

Scientific Evidence:
{evidence_context}

Provide detailed safety analysis in JSON format."""

        try:
            response = self.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                request_id=request_id
            )
            
            return json.loads(response)
            
        except Exception as e:
            logger.error(f"Ingredient safety analysis failed: {str(e)}")
            raise Exception(f"Failed to analyze ingredient safety: {str(e)}")
    
    def evaluate_ingredient_interactions(
        self,
        ingredients: List[str],
        evidence_context: str,
        request_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate potential interactions between ingredients.
        
        Args:
            ingredients: List of ingredient names
            evidence_context: Scientific evidence about interactions
            request_id: Optional request identifier
        
        Returns:
            Dictionary with interaction analysis
        """
        system_prompt = """You are an expert in cosmetic chemistry and ingredient interactions. Analyze potential interactions between the given ingredients based on scientific evidence.

Provide analysis in JSON format with:
- interactions: list of interaction objects with:
  - ingredients: list of interacting ingredient names
  - type: "synergistic", "antagonistic", or "neutral"
  - description: detailed explanation
  - recommendation: usage guidance
- overall_compatibility: overall assessment
- recommendations: general usage recommendations

Focus on scientifically documented interactions."""

        ingredient_list = ", ".join(ingredients)
        user_prompt = f"""Analyze potential interactions between these cosmetic ingredients: {ingredient_list}

Scientific Evidence:
{evidence_context}

Provide interaction analysis in JSON format."""

        try:
            response = self.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                request_id=request_id
            )
            
            return json.loads(response)
            
        except Exception as e:
            logger.error(f"Interaction analysis failed: {str(e)}")
            raise Exception(f"Failed to analyze ingredient interactions: {str(e)}")
    
    def generate_recommendations(
        self,
        analysis_results: Dict[str, Any],
        skin_types: List[str],
        request_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate personalized recommendations based on analysis results.
        
        Args:
            analysis_results: Previous analysis results
            skin_types: List of skin types to consider
            request_id: Optional request identifier
        
        Returns:
            Dictionary with personalized recommendations
        """
        system_prompt = """You are a dermatologist specializing in cosmetic ingredient recommendations. Generate personalized recommendations based on the ingredient analysis for different skin types.

Provide recommendations in JSON format with:
- skin_type_recommendations: object with recommendations for each skin type
- usage_notes: general usage guidance
- alternatives: suggested alternatives if concerns exist
- patch_test_recommended: boolean
- special_considerations: any special notes

Be practical and consumer-focused in your recommendations."""

        skin_type_list = ", ".join(skin_types)
        user_prompt = f"""Generate recommendations based on this ingredient analysis for these skin types: {skin_type_list}

Analysis Results:
{json.dumps(analysis_results, indent=2)}

Provide personalized recommendations in JSON format."""

        try:
            response = self.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                request_id=request_id
            )
            
            return json.loads(response)
            
        except Exception as e:
            logger.error(f"Recommendation generation failed: {str(e)}")
            raise Exception(f"Failed to generate recommendations: {str(e)}")
    
    def validate_json_response(self, response: str) -> bool:
        """
        Validate that a response is valid JSON.
        
        Args:
            response: Response string to validate
        
        Returns:
            Boolean indicating if response is valid JSON
        """
        try:
            json.loads(response)
            return True
        except json.JSONDecodeError:
            return False
    
    def get_token_count_estimate(self, text: str) -> int:
        """
        Estimate token count for text (rough approximation).
        
        Args:
            text: Text to estimate tokens for
        
        Returns:
            Estimated token count
        """
        # Rough approximation: 1 token ≈ 4 characters for English
        return len(text) // 4
    
    def check_api_health(self) -> bool:
        """
        Check if OpenAI API is accessible.
        
        Returns:
            Boolean indicating API health
        """
        try:
            # Simple test completion
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            return bool(response.choices[0].message.content)
        except Exception as e:
            logger.error(f"OpenAI API health check failed: {str(e)}")
            return False
