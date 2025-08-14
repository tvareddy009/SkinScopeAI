"""
Metrics Service

Prometheus metrics collection for monitoring application performance,
request counts, processing times, and system health.
"""

import logging
import time
import threading
from typing import Dict, Any, Optional
from prometheus_client import Counter, Histogram, Gauge, Info, generate_latest, CONTENT_TYPE_LATEST
from .config import Config

logger = logging.getLogger(__name__)

class MetricsService:
    """
    Prometheus metrics service for monitoring SkinScope AI performance.
    Tracks requests, processing times, errors, and system metrics.
    """
    
    def __init__(self):
        self.config = Config()
        self.enabled = self.config.get('ENABLE_METRICS', True)
        
        if not self.enabled:
            logger.info("Metrics collection disabled")
            return
        
        self._initialize_metrics()
        self._start_time = time.time()
    
    def _initialize_metrics(self):
        """Initialize Prometheus metrics."""
        
        # Request counters
        self.request_counter = Counter(
            'skinscope_requests_total',
            'Total number of requests by endpoint and status',
            ['endpoint', 'status']
        )
        
        self.ocr_requests = Counter(
            'skinscope_ocr_requests_total',
            'Total OCR processing requests',
            ['status']
        )
        
        self.ai_requests = Counter(
            'skinscope_ai_requests_total',
            'Total AI/LLM requests',
            ['model', 'status']
        )
        
        self.analysis_requests = Counter(
            'skinscope_analysis_requests_total',
            'Total ingredient analysis requests',
            ['type', 'status']  # type: agentic, direct
        )
        
        # Processing time histograms
        self.request_duration = Histogram(
            'skinscope_request_duration_seconds',
            'Request processing time by operation',
            ['operation'],
            buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, float('inf')]
        )
        
        self.ocr_duration = Histogram(
            'skinscope_ocr_duration_seconds',
            'OCR processing time',
            buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, float('inf')]
        )
        
        self.ai_duration = Histogram(
            'skinscope_ai_duration_seconds',
            'AI/LLM request duration',
            ['model'],
            buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, float('inf')]
        )
        
        self.retrieval_duration = Histogram(
            'skinscope_retrieval_duration_seconds',
            'Document retrieval duration',
            ['search_type'],
            buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, float('inf')]
        )
        
        # Gauges for current state
        self.active_requests = Gauge(
            'skinscope_active_requests',
            'Currently active requests'
        )
        
        self.index_size = Gauge(
            'skinscope_index_size',
            'Number of documents in search index',
            ['index_type']  # bm25, dense
        )
        
        self.memory_usage = Gauge(
            'skinscope_memory_usage_bytes',
            'Memory usage in bytes',
            ['component']
        )
        
        # Info metrics
        self.app_info = Info(
            'skinscope_app_info',
            'Application information'
        )
        
        # Set application info
        self.app_info.info({
            'version': '1.0.0',
            'python_version': str(self._get_python_version()),
            'environment': self.config.get('FLASK_ENV', 'unknown')
        })
        
        # Agentic workflow metrics
        self.agentic_iterations = Histogram(
            'skinscope_agentic_iterations',
            'Number of iterations in agentic workflow',
            buckets=[1, 2, 3, 4, 5, float('inf')]
        )
        
        self.critic_scores = Histogram(
            'skinscope_critic_scores',
            'Critic evaluation scores',
            ['iteration'],
            buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        )
        
        logger.info("Prometheus metrics initialized")
    
    def increment_request_counter(self, endpoint: str, status: str):
        """Increment request counter for endpoint."""
        if not self.enabled:
            return
        
        try:
            self.request_counter.labels(endpoint=endpoint, status=status).inc()
        except Exception as e:
            logger.warning(f"Failed to increment request counter: {str(e)}")
    
    def increment_ocr_counter(self, status: str):
        """Increment OCR request counter."""
        if not self.enabled:
            return
        
        try:
            self.ocr_requests.labels(status=status).inc()
        except Exception as e:
            logger.warning(f"Failed to increment OCR counter: {str(e)}")
    
    def increment_ai_counter(self, model: str, status: str):
        """Increment AI request counter."""
        if not self.enabled:
            return
        
        try:
            self.ai_requests.labels(model=model, status=status).inc()
        except Exception as e:
            logger.warning(f"Failed to increment AI counter: {str(e)}")
    
    def increment_analysis_counter(self, analysis_type: str, status: str):
        """Increment analysis request counter."""
        if not self.enabled:
            return
        
        try:
            self.analysis_requests.labels(type=analysis_type, status=status).inc()
        except Exception as e:
            logger.warning(f"Failed to increment analysis counter: {str(e)}")
    
    def record_request_duration(self, operation: str, duration: float):
        """Record request processing duration."""
        if not self.enabled:
            return
        
        try:
            self.request_duration.labels(operation=operation).observe(duration)
        except Exception as e:
            logger.warning(f"Failed to record request duration: {str(e)}")
    
    def record_ocr_duration(self, duration: float):
        """Record OCR processing duration."""
        if not self.enabled:
            return
        
        try:
            self.ocr_duration.observe(duration)
        except Exception as e:
            logger.warning(f"Failed to record OCR duration: {str(e)}")
    
    def record_ai_duration(self, model: str, duration: float):
        """Record AI request duration."""
        if not self.enabled:
            return
        
        try:
            self.ai_duration.labels(model=model).observe(duration)
        except Exception as e:
            logger.warning(f"Failed to record AI duration: {str(e)}")
    
    def record_retrieval_duration(self, search_type: str, duration: float):
        """Record retrieval duration."""
        if not self.enabled:
            return
        
        try:
            self.retrieval_duration.labels(search_type=search_type).observe(duration)
        except Exception as e:
            logger.warning(f"Failed to record retrieval duration: {str(e)}")
    
    def set_active_requests(self, count: int):
        """Set number of active requests."""
        if not self.enabled:
            return
        
        try:
            self.active_requests.set(count)
        except Exception as e:
            logger.warning(f"Failed to set active requests: {str(e)}")
    
    def set_index_size(self, index_type: str, size: int):
        """Set index size metric."""
        if not self.enabled:
            return
        
        try:
            self.index_size.labels(index_type=index_type).set(size)
        except Exception as e:
            logger.warning(f"Failed to set index size: {str(e)}")
    
    def set_memory_usage(self, component: str, bytes_used: int):
        """Set memory usage metric."""
        if not self.enabled:
            return
        
        try:
            self.memory_usage.labels(component=component).set(bytes_used)
        except Exception as e:
            logger.warning(f"Failed to set memory usage: {str(e)}")
    
    def record_agentic_iterations(self, iteration_count: int):
        """Record number of agentic workflow iterations."""
        if not self.enabled:
            return
        
        try:
            self.agentic_iterations.observe(iteration_count)
        except Exception as e:
            logger.warning(f"Failed to record agentic iterations: {str(e)}")
    
    def record_critic_score(self, iteration: int, score: float):
        """Record critic evaluation score."""
        if not self.enabled:
            return
        
        try:
            self.critic_scores.labels(iteration=str(iteration)).observe(score)
        except Exception as e:
            logger.warning(f"Failed to record critic score: {str(e)}")
    
    def generate_metrics(self) -> str:
        """Generate Prometheus metrics output."""
        if not self.enabled:
            return "# Metrics disabled\n"
        
        try:
            return generate_latest()
        except Exception as e:
            logger.error(f"Failed to generate metrics: {str(e)}")
            return f"# Error generating metrics: {str(e)}\n"
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of key metrics for health checks."""
        if not self.enabled:
            return {"metrics_enabled": False}
        
        try:
            uptime = time.time() - self._start_time
            
            return {
                "metrics_enabled": True,
                "uptime_seconds": uptime,
                "total_requests": self._get_counter_value(self.request_counter),
                "total_ocr_requests": self._get_counter_value(self.ocr_requests),
                "total_ai_requests": self._get_counter_value(self.ai_requests),
                "total_analysis_requests": self._get_counter_value(self.analysis_requests),
                "active_requests": self._get_gauge_value(self.active_requests)
            }
        except Exception as e:
            logger.error(f"Failed to get metrics summary: {str(e)}")
            return {"metrics_enabled": True, "error": str(e)}
    
    def _get_counter_value(self, counter) -> float:
        """Get total value from a counter metric."""
        try:
            return sum(sample.value for sample in counter.collect()[0].samples)
        except Exception:
            return 0.0
    
    def _get_gauge_value(self, gauge) -> float:
        """Get current value from a gauge metric."""
        try:
            samples = list(gauge.collect()[0].samples)
            return samples[0].value if samples else 0.0
        except Exception:
            return 0.0
    
    def _get_python_version(self) -> str:
        """Get Python version string."""
        try:
            import sys
            return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        except Exception:
            return "unknown"
    
    def health_check(self) -> bool:
        """Perform basic health check of metrics system."""
        if not self.enabled:
            return True
        
        try:
            # Try to generate metrics
            metrics_output = self.generate_metrics()
            return len(metrics_output) > 0
        except Exception as e:
            logger.error(f"Metrics health check failed: {str(e)}")
            return False
    
    class RequestTracker:
        """Context manager for tracking request metrics."""
        
        def __init__(self, metrics_service: 'MetricsService', operation: str):
            self.metrics_service = metrics_service
            self.operation = operation
            self.start_time = None
        
        def __enter__(self):
            self.start_time = time.time()
            if self.metrics_service.enabled:
                self.metrics_service.set_active_requests(
                    self.metrics_service._get_gauge_value(self.metrics_service.active_requests) + 1
                )
            return self
        
        def __exit__(self, exc_type, exc_val, exc_tb):
            if self.start_time and self.metrics_service.enabled:
                duration = time.time() - self.start_time
                self.metrics_service.record_request_duration(self.operation, duration)
                self.metrics_service.set_active_requests(
                    max(0, self.metrics_service._get_gauge_value(self.metrics_service.active_requests) - 1)
                )
                
                # Record success/failure
                status = 'error' if exc_type else 'success'
                self.metrics_service.increment_request_counter(self.operation, status)
    
    def track_request(self, operation: str):
        """Get a request tracker context manager."""
        return self.RequestTracker(self, operation)
