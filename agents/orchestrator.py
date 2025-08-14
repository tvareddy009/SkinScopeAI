"""
Agentic Orchestrator

Manages the iterative Answer → Critic → Rewrite → Answer workflow.
Coordinates between all agents, implements stopping criteria, and provides
streaming updates for real-time user feedback during analysis.
"""

import logging
import time
from typing import Dict, List, Any, Generator, Optional
from services.config import Config
from services.retrieval.retrieval_service import RetrievalService
from services.metrics import MetricsService
from .answerer import IngredientAnswerer
from .critic import AnalysisCritic
from .rewriter import QueryRewriter
from .source_picker import SourcePicker

logger = logging.getLogger(__name__)

class AgenticOrchestrator:
    """
    Orchestrates the agentic workflow for iterative improvement of ingredient analysis.
    Manages the loop: Query → Retrieve → Answer → Critic → Rewrite → (repeat until satisfied)
    """
    
    def __init__(self):
        self.config = Config()
        self.retrieval_service = RetrievalService()
        self.metrics = MetricsService()
        
        # Initialize agents
        self.answerer = IngredientAnswerer()
        self.critic = AnalysisCritic()
        self.rewriter = QueryRewriter()
        self.source_picker = SourcePicker()
        
        # Configuration
        self.max_iterations = self.config.get('MAX_ITERATIONS', 3)
        self.critic_threshold = self.config.get('CRITIC_THRESHOLD', 0.7)
        self.enable_rewriting = self.config.get('ENABLE_REWRITING', True)
    
    def analyze_with_streaming(
        self, 
        ingredient_text: str, 
        request_id: str
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Perform agentic analysis with real-time streaming updates.
        
        Args:
            ingredient_text: Raw ingredient list text
            request_id: Unique request identifier
        
        Yields:
            Dictionary events for streaming to frontend
        """
        start_time = time.time()
        iteration = 0
        current_query = ingredient_text
        best_analysis = None
        best_score = 0.0
        
        try:
            yield {
                'type': 'iteration_start',
                'iteration': iteration + 1,
                'query': current_query[:100] + '...' if len(current_query) > 100 else current_query,
                'message': 'Starting agentic analysis workflow...'
            }
            
            while iteration < self.max_iterations:
                iteration += 1
                iteration_start = time.time()
                
                yield {
                    'type': 'iteration_start',
                    'iteration': iteration,
                    'message': f'Starting iteration {iteration}...'
                }
                
                # Step 1: Source picking and retrieval
                yield {
                    'type': 'step',
                    'step': 'source_picking',
                    'message': 'Selecting optimal retrieval strategy...'
                }
                
                # Get previous feedback for strategy adjustment
                previous_feedback = getattr(self, '_last_feedback', None)
                strategy = self.source_picker.select_retrieval_strategy(
                    current_query, 
                    previous_feedback, 
                    iteration
                )
                
                yield {
                    'type': 'step',
                    'step': 'retrieval',
                    'message': f'Retrieving evidence (mode: {strategy["search_mode"]})...'
                }
                
                # Retrieve evidence
                evidence = self.retrieval_service.search(
                    current_query,
                    max_results=strategy['max_results'],
                    search_mode=strategy['search_mode'],
                    dense_weight=strategy['dense_weight'],
                    sparse_weight=strategy['sparse_weight'],
                    enable_reranking=strategy['enable_reranking'],
                    rerank_top_k=strategy['rerank_top_k']
                )
                
                yield {
                    'type': 'step',
                    'step': 'analysis',
                    'message': f'Analyzing {len(evidence)} evidence sources...'
                }
                
                # Step 2: Generate analysis
                analysis = self.answerer.analyze_ingredients(
                    ingredient_text,
                    evidence,
                    f"{request_id}_iter_{iteration}"
                )
                
                yield {
                    'type': 'step',
                    'step': 'criticism',
                    'message': 'Evaluating analysis quality...'
                }
                
                # Step 3: Critic evaluation
                score, feedback = self.critic.evaluate_analysis(
                    current_query,
                    analysis,
                    evidence,
                    f"{request_id}_iter_{iteration}"
                )
                
                # Store feedback for next iteration
                self._last_feedback = feedback
                
                # Track best result
                if score > best_score:
                    best_score = score
                    best_analysis = analysis
                
                iteration_time = time.time() - iteration_start
                
                yield {
                    'type': 'iteration_complete',
                    'iteration': iteration,
                    'score': score,
                    'threshold': self.critic_threshold,
                    'time': iteration_time,
                    'evidence_count': len(evidence),
                    'feedback': {
                        'strengths': feedback.get('strengths', []),
                        'weaknesses': feedback.get('weaknesses', [])[:3],  # Limit for UI
                        'score_breakdown': {
                            'grounding': feedback.get('grounding_score', 0),
                            'completeness': feedback.get('completeness_score', 0),
                            'accuracy': feedback.get('accuracy_score', 0),
                            'citations': feedback.get('citation_score', 0)
                        }
                    }
                }
                
                # Check stopping criteria
                if self._should_stop(score, feedback, iteration):
                    yield {
                        'type': 'stopping',
                        'reason': self._get_stop_reason(score, feedback, iteration),
                        'final_score': score
                    }
                    break
                
                # Step 4: Query rewriting for next iteration
                if iteration < self.max_iterations and self.enable_rewriting:
                    yield {
                        'type': 'step',
                        'step': 'rewriting',
                        'message': 'Improving query for next iteration...'
                    }
                    
                    if self.rewriter.should_rewrite(feedback):
                        current_query = self.rewriter.rewrite_query(
                            current_query,
                            feedback,
                            f"{request_id}_iter_{iteration}",
                            iteration
                        )
                        
                        yield {
                            'type': 'query_rewritten',
                            'new_query': current_query[:100] + '...' if len(current_query) > 100 else current_query,
                            'iteration': iteration
                        }
            
            # Final result
            total_time = time.time() - start_time
            final_analysis = best_analysis or analysis
            
            # Record metrics
            self.metrics.record_request_duration('agentic_analysis', total_time)
            self.metrics.increment_request_counter('agentic_analysis', 'complete')
            
            yield {
                'type': 'result',
                'data': self._format_analysis_for_response(final_analysis),
                'final_score': best_score,
                'total_iterations': iteration,
                'total_time': total_time,
                'request_id': request_id
            }
            
        except Exception as e:
            logger.error(f"Agentic analysis error for request {request_id}: {str(e)}")
            self.metrics.increment_request_counter('agentic_analysis', 'error')
            
            yield {
                'type': 'error',
                'message': f'Analysis failed: {str(e)}',
                'request_id': request_id
            }
    
    def direct_analysis(self, ingredient_text: str, request_id: str) -> Dict[str, Any]:
        """
        Perform direct analysis without agentic loop (for comparison/speed).
        
        Args:
            ingredient_text: Raw ingredient list text
            request_id: Unique request identifier
        
        Returns:
            Analysis result dictionary
        """
        try:
            start_time = time.time()
            
            # Simple retrieval with default strategy
            evidence = self.retrieval_service.search(
                ingredient_text,
                max_results=15,
                search_mode='hybrid'
            )
            
            # Generate analysis
            analysis = self.answerer.analyze_ingredients(
                ingredient_text,
                evidence,
                request_id
            )
            
            duration = time.time() - start_time
            self.metrics.record_request_duration('direct_analysis', duration)
            self.metrics.increment_request_counter('direct_analysis', 'complete')
            
            return self._format_analysis_for_response(analysis)
            
        except Exception as e:
            logger.error(f"Direct analysis error for request {request_id}: {str(e)}")
            self.metrics.increment_request_counter('direct_analysis', 'error')
            raise Exception(f"Analysis failed: {str(e)}")
    
    def _should_stop(
        self, 
        score: float, 
        feedback: Dict[str, Any], 
        iteration: int
    ) -> bool:
        """Determine if the agentic loop should stop."""
        
        # Stop if quality threshold met
        if score >= self.critic_threshold:
            return True
        
        # Stop at max iterations
        if iteration >= self.max_iterations:
            return True
        
        # Use critic's recommendation
        return not self.critic.should_continue_iteration(
            score, feedback, iteration, self.max_iterations
        )
    
    def _get_stop_reason(
        self, 
        score: float, 
        feedback: Dict[str, Any], 
        iteration: int
    ) -> str:
        """Get human-readable reason for stopping."""
        
        if score >= self.critic_threshold:
            return f"Quality threshold met (score: {score:.2f})"
        elif iteration >= self.max_iterations:
            return f"Maximum iterations reached ({self.max_iterations})"
        else:
            return "No further improvement expected"
    
    def _format_analysis_for_response(self, analysis) -> Dict[str, Any]:
        """Format analysis object for JSON response."""
        
        return {
            'overall_safety_rating': analysis.overall_safety_rating,
            'overall_assessment': analysis.overall_assessment,
            'ingredients': [
                {
                    'name': ing.name,
                    'inci_name': ing.inci_name,
                    'purpose': ing.purpose,
                    'safety': {
                        'rating': ing.safety.rating,
                        'concerns': ing.safety.concerns,
                        'benefits': ing.safety.benefits,
                        'notes': ing.safety.notes
                    },
                    'citation_ids': ing.citation_ids
                }
                for ing in analysis.ingredients
            ],
            'interactions': analysis.interactions,
            'recommendations': analysis.recommendations,
            'citations': [
                {
                    'id': cite.id,
                    'title': cite.title,
                    'relevance': cite.relevance
                }
                for cite in analysis.citations
            ],
            'metadata': {
                'evidence_count': analysis.evidence_count,
                'processed_ingredient_count': analysis.processed_ingredient_count,
                'analysis_timestamp': time.time()
            }
        }
