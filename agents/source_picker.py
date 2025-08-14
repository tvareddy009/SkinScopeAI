"""
Source Picker Agent

Selects optimal retrieval strategies and parameters based on query characteristics
and previous iteration feedback. Chooses between different search modes (dense vs sparse),
adjusts result counts, and optimizes retrieval for specific ingredient types.
"""

import logging
import re
from typing import Dict, List, Any, Tuple
from services.ingredient_service import IngredientService

logger = logging.getLogger(__name__)

class SourcePicker:
    """
    Optimizes retrieval strategy based on query characteristics.
    Selects search parameters, result counts, and retrieval modes
    to maximize relevant evidence for ingredient analysis.
    """
    
    def __init__(self):
        self.ingredient_service = IngredientService()
    
    def select_retrieval_strategy(
        self, 
        query: str,
        critic_feedback: Dict[str, Any] = None,
        iteration_count: int = 1
    ) -> Dict[str, Any]:
        """
        Select optimal retrieval parameters for the given query.
        
        Args:
            query: Ingredient query text
            critic_feedback: Feedback from previous iterations
            iteration_count: Current iteration number
        
        Returns:
            Dictionary with retrieval configuration
        """
        try:
            # Analyze query characteristics
            query_analysis = self._analyze_query(query)
            
            # Base retrieval parameters
            strategy = {
                'search_mode': 'hybrid',  # hybrid, dense, sparse
                'max_results': 20,
                'dense_weight': 0.6,
                'sparse_weight': 0.4,
                'rerank_top_k': 10,
                'enable_reranking': True,
                'query_expansion': False
            }
            
            # Adjust based on query characteristics
            strategy = self._adjust_for_query_type(strategy, query_analysis)
            
            # Adjust based on critic feedback
            if critic_feedback:
                strategy = self._adjust_for_feedback(strategy, critic_feedback, iteration_count)
            
            # Apply iteration-specific adjustments
            strategy = self._adjust_for_iteration(strategy, iteration_count)
            
            logger.info(f"Selected retrieval strategy: {strategy}")
            return strategy
            
        except Exception as e:
            logger.error(f"Strategy selection error: {str(e)}")
            # Return safe defaults
            return {
                'search_mode': 'hybrid',
                'max_results': 15,
                'dense_weight': 0.6,
                'sparse_weight': 0.4,
                'rerank_top_k': 8,
                'enable_reranking': True,
                'query_expansion': False
            }
    
    def _analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze query characteristics to inform retrieval strategy."""
        
        analysis = {
            'length': len(query.split()),
            'ingredient_count': 0,
            'has_inci_names': False,
            'has_chemical_names': False,
            'has_safety_terms': False,
            'complexity_score': 0.0,
            'dominant_categories': []
        }
        
        try:
            # Parse ingredients
            parsed_ingredients = self.ingredient_service.parse_ingredients(query)
            analysis['ingredient_count'] = len(parsed_ingredients)
            
            # Check for INCI names (typically all caps or standardized format)
            inci_pattern = r'\b[A-Z][A-Z\s]+[A-Z]\b'
            analysis['has_inci_names'] = bool(re.search(inci_pattern, query))
            
            # Check for chemical names (contains common chemical suffixes)
            chemical_suffixes = ['acid', 'ate', 'ine', 'ol', 'yl', 'oxide', 'sulfate', 'carbonate']
            analysis['has_chemical_names'] = any(suffix in query.lower() for suffix in chemical_suffixes)
            
            # Check for safety-related terms
            safety_terms = ['irritant', 'sensitizer', 'toxic', 'safe', 'allergen', 'comedogenic']
            analysis['has_safety_terms'] = any(term in query.lower() for term in safety_terms)
            
            # Calculate complexity score
            complexity_factors = [
                analysis['ingredient_count'] / 10.0,  # More ingredients = more complex
                len(query.split()) / 50.0,  # Longer queries = more complex
                0.2 if analysis['has_chemical_names'] else 0.0,
                0.1 if analysis['has_safety_terms'] else 0.0
            ]
            analysis['complexity_score'] = min(1.0, sum(complexity_factors))
            
            # Identify dominant ingredient categories
            if parsed_ingredients:
                canonicalized = self.ingredient_service.canonicalize_ingredients(parsed_ingredients)
                all_tags = []
                for ing in canonicalized:
                    all_tags.extend(ing.get('tags', []))
                
                # Count tag frequencies
                tag_counts = {}
                for tag in all_tags:
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1
                
                # Get most common categories
                if tag_counts:
                    sorted_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)
                    analysis['dominant_categories'] = [tag for tag, count in sorted_tags[:3]]
            
        except Exception as e:
            logger.error(f"Query analysis error: {str(e)}")
        
        return analysis
    
    def _adjust_for_query_type(
        self, 
        strategy: Dict[str, Any], 
        query_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Adjust strategy based on query characteristics."""
        
        # Simple ingredient lists favor sparse search (exact matching)
        if (query_analysis['ingredient_count'] > 5 and 
            not query_analysis['has_safety_terms'] and
            query_analysis['complexity_score'] < 0.3):
            strategy['search_mode'] = 'sparse_heavy'
            strategy['sparse_weight'] = 0.7
            strategy['dense_weight'] = 0.3
        
        # Complex queries with safety terms favor dense search (semantic matching)
        elif (query_analysis['has_safety_terms'] or 
              query_analysis['complexity_score'] > 0.6):
            strategy['search_mode'] = 'dense_heavy'
            strategy['dense_weight'] = 0.8
            strategy['sparse_weight'] = 0.2
            strategy['max_results'] = 25  # Get more diverse results
        
        # INCI-heavy queries benefit from exact matching
        if query_analysis['has_inci_names']:
            strategy['sparse_weight'] = min(1.0, strategy['sparse_weight'] + 0.2)
            strategy['dense_weight'] = max(0.0, strategy['dense_weight'] - 0.2)
        
        # High ingredient count needs more results
        if query_analysis['ingredient_count'] > 8:
            strategy['max_results'] = min(30, strategy['max_results'] + 10)
            strategy['rerank_top_k'] = min(15, strategy['rerank_top_k'] + 5)
        
        # Specific ingredient categories
        hazardous_categories = ['irritant', 'sensitizer', 'toxic', 'restricted']
        if any(cat in query_analysis['dominant_categories'] for cat in hazardous_categories):
            strategy['max_results'] += 5  # Need more safety evidence
            strategy['enable_reranking'] = True  # Ensure quality ranking
        
        return strategy
    
    def _adjust_for_feedback(
        self, 
        strategy: Dict[str, Any], 
        feedback: Dict[str, Any],
        iteration: int
    ) -> Dict[str, Any]:
        """Adjust strategy based on critic feedback."""
        
        grounding_score = feedback.get('grounding_score', 0.5)
        completeness_score = feedback.get('completeness_score', 0.5)
        citation_score = feedback.get('citation_score', 0.5)
        
        # Poor grounding suggests need for better evidence
        if grounding_score < 0.5:
            strategy['max_results'] += 5
            strategy['enable_reranking'] = True
            strategy['rerank_top_k'] = min(20, strategy['rerank_top_k'] + 3)
        
        # Poor completeness suggests need for broader search
        if completeness_score < 0.5:
            strategy['search_mode'] = 'hybrid'  # Ensure both dense and sparse
            strategy['max_results'] += 8
            strategy['query_expansion'] = True
        
        # Poor citations suggest need for more authoritative sources
        if citation_score < 0.4:
            strategy['dense_weight'] += 0.1  # Dense search finds more academic content
            strategy['sparse_weight'] = max(0.1, strategy['sparse_weight'] - 0.1)
        
        # Missing specific aspects
        missing_aspects = feedback.get('missing_aspects', [])
        if 'safety assessment' in str(missing_aspects).lower():
            strategy['max_results'] += 5
        if 'ingredient interactions' in str(missing_aspects).lower():
            strategy['dense_weight'] += 0.1  # Better for finding interaction studies
        
        return strategy
    
    def _adjust_for_iteration(
        self, 
        strategy: Dict[str, Any], 
        iteration: int
    ) -> Dict[str, Any]:
        """Apply iteration-specific adjustments."""
        
        # First iteration: balanced approach
        if iteration == 1:
            pass  # Use base strategy
        
        # Second iteration: cast wider net
        elif iteration == 2:
            strategy['max_results'] += 5
            strategy['rerank_top_k'] = min(15, strategy['rerank_top_k'] + 2)
            
        # Third+ iteration: focus on quality
        else:
            strategy['enable_reranking'] = True
            strategy['rerank_top_k'] = min(20, strategy['max_results'])
            # Shift toward dense search for nuanced results
            strategy['dense_weight'] = min(0.8, strategy['dense_weight'] + 0.1)
            strategy['sparse_weight'] = max(0.2, strategy['sparse_weight'] - 0.1)
        
        return strategy
    
    def get_search_filters(self, query_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Get additional search filters based on query characteristics."""
        
        filters = {
            'min_relevance_score': 0.1,
            'prefer_recent': False,
            'require_peer_reviewed': False,
            'filter_duplicates': True
        }
        
        # Safety-focused queries prefer peer-reviewed sources
        if query_analysis.get('has_safety_terms', False):
            filters['require_peer_reviewed'] = True
            filters['min_relevance_score'] = 0.2
        
        # High complexity queries need higher quality threshold
        if query_analysis.get('complexity_score', 0) > 0.7:
            filters['min_relevance_score'] = 0.15
            filters['prefer_recent'] = True
        
        return filters
