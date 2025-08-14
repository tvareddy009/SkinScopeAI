# SkinScope AI - Intelligent Skincare Ingredient Analysis

An AI-powered web application that analyzes skincare product ingredients for safety, compatibility, and potential hazards using advanced OCR, hybrid retrieval, and agentic AI workflows.

## Features

- **OCR Processing**: Extract ingredient lists from product images using EasyOCR
- **AI Analysis**: Comprehensive ingredient safety analysis using OpenAI GPT-4o
- **Hybrid Retrieval**: Combine BM25 and dense vector search with FAISS indexing
- **Agentic Workflow**: Self-improving analysis through Answer → Critic → Rewrite cycles
- **INCI Canonicalization**: Standardize ingredient names using INCI nomenclature
- **Research Integration**: Upload and index scientific papers for evidence-based analysis
- **Real-time Streaming**: Server-Sent Events for live analysis updates
- **Dark Theme UI**: Modern, responsive interface optimized for ingredient analysis

## Quick Start

### Local Development

1. **Clone and Setup**
   ```bash
   git clone <repository-url>
   cd skinscope-ai
   ```

2. **Environment Configuration**
   ```bash
   cp .env.example .env
   # Edit .env with your OpenAI API key and other configurations
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize Data**
   ```bash
   # Build initial search indices
   python scripts/build_index.py
   ```

5. **Run Application**
   ```bash
   # Using the convenience script
   ./scripts/run_dev.sh
   
   # Or manually
   export FLASK_ENV=development
   python main.py
   ```

6. **Access Application**
   Open http://localhost:5000 in your browser

### Required Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key for GPT-4o access
- `SESSION_SECRET`: Flask session secret key
- Additional configuration options available in `.env.example`

## Architecture

### Core Components

- **Flask Backend**: Web server with SSE streaming capabilities
- **Agents**: Agentic workflow components for self-improving analysis
- **Services**: Core functionality (AI, OCR, retrieval, metrics)
- **Retrieval System**: Hybrid BM25 + vector search with cross-encoder reranking

### Agentic Workflow

1. **Answerer**: Generates initial ingredient analysis with citations
2. **Critic**: Evaluates response quality and grounding (0-1 score)
3. **Rewriter**: Improves queries with INCI terms and synonyms
4. **Orchestrator**: Manages the iterative improvement loop

### Data Flow

1. User uploads product image or enters ingredient list
2. OCR extracts text from images
3. Agentic workflow analyzes ingredients:
   - Retrieves relevant research from indexed papers
   - Generates comprehensive safety analysis
   - Self-critiques and improves response quality
4. Real-time results streamed to user interface

## API Endpoints

- `GET /` - Main application interface
- `POST /upload` - Upload product images for OCR
- `POST /analyze` - Analyze ingredient text (with SSE streaming)
- `POST /upload_research` - Upload research papers for indexing
- `POST /reindex` - Rebuild search indices
- `GET /health` - Health check
- `GET /metrics` - Prometheus metrics

## Development

### Project Structure

