# SkinScope AI - Intelligent Skincare Ingredient Analysis

## Overview

SkinScope AI is an advanced web application that analyzes skincare product ingredients for safety, compatibility, and potential hazards using AI-powered analysis. The application combines optical character recognition (OCR), hybrid search retrieval, and agentic AI workflows to provide comprehensive, evidence-based ingredient assessments backed by scientific literature.

The system employs an innovative agentic workflow that iteratively improves analysis quality through an Answer → Critic → Rewrite cycle, ensuring thorough and accurate ingredient evaluations. Users can upload product images for OCR processing or manually input ingredient lists, and receive detailed safety assessments with scientific citations.

## User Preferences

Preferred communication style: Simple, everyday language.
Performance preference: Fast analysis capabilities - user prioritizes quick/efficient processing.

## Recent Changes (August 15, 2025)

- **MAJOR BREAKTHROUGH: Perfect Ingredient Extraction** - Successfully implemented server-side OCR extraction that accurately identifies and extracts actual ingredient lists
- **Last Occurrence Algorithm** - Implemented smart detection that finds the LAST "Ingredients:" section, avoiding marketing text confusion
- **Server-Client Integration** - Fixed frontend to use server's pre-cleaned ingredient results directly, eliminating client-side pattern conflicts
- **Real NIVEA Product Success** - Successfully extracted complete 15-ingredient list: "Water, Mineral Oil, Isohexadecane, Glycerin, Isopropyl Palmitate, Petrolatum, PEG-40 Sorbitan Perisostearate, Polyglyceryl-3 Diisostearate, Prunus Amygdalus Dulcis Oil, Tocopherol, Magnesium Sulfate, Fragrance, Citric Acid, Sodium Citrate, Potassium Sorbate"
- **OCR Text Targeting Fix** - System now reliably distinguishes between marketing text and actual ingredient lists
- **Comprehensive End-to-End Validation** - Confirmed complete workflow from image upload → OCR → ingredient extraction → AI analysis
- **AI Safety Scoring Integration** - Added intelligent ingredient safety analysis with 1-10 scoring system
- **Real-time Safety Feedback** - Implemented immediate safety insights during analysis workflow
- **Smart Safety Display** - Color-coded safety results with overall scores and individual ingredient analysis
- **Performance Optimization** - Fixed OCR timeout issues and improved error handling for better user experience
- **Comprehensive Safety Analysis** - AI provides detailed explanations, safety concerns, and benefits for each ingredient
- **Real-time Feedback** - Immediate safety scores (1-10) while comprehensive analysis continues in background
- **Enhanced OCR Pattern Recognition** - Added support for EOP/INCI format and ingredient-rich text extraction
- **Robust Ingredient Detection** - System now handles multiple ingredient list formats beyond standard "Ingredients:" labels
- **Complete OCR Integration** - Fixed server cleaning issues, now successfully extracts ingredients from complex product text
- Fixed Bootstrap JavaScript compatibility issues for camera modal functionality
- Redesigned "How it works" UI section with modern gradient design, step-by-step workflow icons, and feature highlight tags  
- Enhanced camera modal with fallback implementations for better cross-device compatibility
- Successfully validated complete end-to-end workflow: camera capture → OCR extraction → AI analysis
- Confirmed fast analysis performance (~15 seconds for comprehensive ingredient safety assessment)

## System Architecture

### Frontend Architecture
- **Framework**: Vanilla JavaScript with Bootstrap 5 for responsive UI
- **Theme**: Dark theme optimized for ingredient analysis workflows
- **Real-time Updates**: Server-Sent Events (SSE) for streaming analysis progress
- **File Upload**: Multi-format support (images for OCR, PDFs for research papers)
- **Interactive Results**: Collapsible accordion interface for ingredient details

### Backend Architecture
- **Framework**: Flask with Python 3.x
- **Application Pattern**: Service-oriented architecture with clear separation of concerns
- **Main Components**:
  - `app.py`: Flask application with route handlers and SSE streaming
  - `services/`: Core business logic modules (AI, OCR, PDF processing, etc.)
  - `agents/`: Agentic workflow components for iterative analysis improvement

### Agentic Workflow System
- **Orchestrator Pattern**: Central coordinator managing the analysis loop
- **Agent Components**:
  - **Answerer**: Generates comprehensive ingredient analyses with citations
  - **Critic**: Evaluates analysis quality and provides improvement feedback (0-1 scoring)
  - **Rewriter**: Expands queries with INCI names and chemical synonyms
  - **Source Picker**: Optimizes retrieval strategies based on query characteristics
- **Iteration Control**: Maximum iterations (3) with quality threshold stopping criteria (0.7)

### AI Integration
- **Provider**: OpenAI GPT-4o for structured analysis generation
- **Response Format**: JSON-safe completions with Pydantic schema validation
- **Request Management**: Retry logic, error handling, and request tracking
- **Temperature**: Low temperature (0.1) for consistent, factual responses

### Search and Retrieval Architecture
- **Hybrid Search**: Combines BM25 sparse retrieval with dense vector search
- **Vector Store**: FAISS indexing with HNSW algorithm for efficient similarity search
- **Embeddings**: Sentence transformers (all-MiniLM-L6-v2) for semantic understanding
- **Reranking**: Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) for relevance optimization
- **Index Management**: Persistent storage with rebuild capabilities

### Data Processing Pipeline
- **OCR Engine**: EasyOCR with preprocessing pipeline for ingredient text extraction
- **Ingredient Parsing**: Custom tokenization with INCI name canonicalization
- **PDF Processing**: Multiple extraction methods (PyMuPDF, PyPDF2) for research papers
- **Text Chunking**: Document segmentation for optimal retrieval performance

### Monitoring and Metrics
- **Metrics System**: Prometheus-compatible metrics for request tracking and performance monitoring
- **Request Tracing**: UUID-based request identification for debugging and analysis
- **Performance Tracking**: Processing time histograms and error rate monitoring

## External Dependencies

### AI and Machine Learning
- **OpenAI API**: GPT-4o for ingredient analysis and agentic reasoning
- **sentence-transformers**: Text embeddings for semantic search
- **EasyOCR**: Optical character recognition for ingredient extraction from images
- **PyTorch**: Machine learning framework for local model inference

### Search and Indexing
- **FAISS**: Facebook's similarity search library for vector indexing
- **rank-bm25**: BM25 implementation for sparse retrieval
- **NLTK**: Natural language processing toolkit for text preprocessing

### Web Framework and Server
- **Flask**: Python web framework for API endpoints and SSE streaming
- **Werkzeug**: WSGI utilities and file upload handling
- **Bootstrap 5**: Frontend CSS framework for responsive UI
- **Feather Icons**: Icon library for consistent UI elements

### File Processing
- **PyMuPDF (fitz)**: Primary PDF text extraction library
- **PyPDF2**: Fallback PDF processing for reliability
- **Pillow (PIL)**: Image processing for OCR preprocessing
- **OpenCV**: Computer vision library for image enhancement

### Data Management
- **pandas**: Data manipulation for ingredient databases and CSV processing
- **numpy**: Numerical computing for vector operations
- **Pydantic**: Data validation and serialization for structured responses

### Development and Monitoring
- **prometheus-client**: Metrics collection and monitoring
- **python-dotenv**: Environment variable management
- **logging**: Built-in Python logging for debugging and monitoring

Note: The application is designed to work with various database backends through potential future integration, though currently uses file-based storage for indices and documents.