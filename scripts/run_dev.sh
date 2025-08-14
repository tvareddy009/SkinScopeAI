#!/bin/bash

# SkinScope AI Development Runner
# Convenience script to run the application in development mode

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_color() {
    printf "${1}${2}${NC}\n"
}

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

print_color $BLUE "🚀 SkinScope AI Development Setup"
print_color $BLUE "================================"

# Check Python version
if command_exists python3; then
    PYTHON_VERSION=$(python3 --version | cut -d" " -f2)
    print_color $GREEN "✅ Python found: $PYTHON_VERSION"
else
    print_color $RED "❌ Python 3 not found. Please install Python 3.8 or higher."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    print_color $YELLOW "📦 Creating virtual environment..."
    python3 -m venv venv
    print_color $GREEN "✅ Virtual environment created"
fi

# Activate virtual environment
print_color $YELLOW "🔄 Activating virtual environment..."
source venv/bin/activate

# Check if .env file exists
if [ ! -f ".env" ]; then
    print_color $YELLOW "⚙️  Creating .env file from template..."
    cp .env.example .env
    print_color $YELLOW "📝 Please edit .env file with your configuration:"
    print_color $YELLOW "   - Add your OPENAI_API_KEY"
    print_color $YELLOW "   - Adjust other settings as needed"
    
    # Prompt user to edit .env
    read -p "Press Enter after editing .env file, or Ctrl+C to exit..."
fi

# Load environment variables
if [ -f ".env" ]; then
    print_color $YELLOW "📋 Loading environment variables..."
    export $(grep -v '^#' .env | xargs)
    print_color $GREEN "✅ Environment variables loaded"
else
    print_color $RED "❌ .env file not found"
    exit 1
fi

# Check for OpenAI API key
if [ -z "$OPENAI_API_KEY" ]; then
    print_color $RED "❌ OPENAI_API_KEY not set in .env file"
    print_color $YELLOW "Please add your OpenAI API key to the .env file"
    exit 1
fi

# Install dependencies
print_color $YELLOW "📦 Installing dependencies..."
pip install -r requirements.txt >/dev/null 2>&1 || {
    print_color $RED "❌ Failed to install dependencies"
    print_color $YELLOW "Please check requirements.txt and try running:"
    print_color $YELLOW "pip install -r requirements.txt"
    exit 1
}
print_color $GREEN "✅ Dependencies installed"

# Create necessary directories
print_color $YELLOW "📁 Creating necessary directories..."
mkdir -p uploads
mkdir -p research_papers
mkdir -p faiss_index
mkdir -p data
print_color $GREEN "✅ Directories created"

# Check if search indices exist
if [ ! -f "faiss_index/bm25_index.pkl" ] || [ ! -f "faiss_index/dense_index.faiss" ]; then
    print_color $YELLOW "🔍 Search indices not found. Building initial indices..."
    
    # Check if we have any research papers
    PDF_COUNT=$(find research_papers -name "*.pdf" 2>/dev/null | wc -l)
    
    if [ "$PDF_COUNT" -eq 0 ]; then
        print_color $YELLOW "📚 No research papers found. Building with sample data only..."
        python3 scripts/build_index.py --no-samples || {
            print_color $YELLOW "⚠️  Index build failed, but continuing with empty indices..."
        }
    else
        print_color $GREEN "📚 Found $PDF_COUNT PDF files. Building indices..."
        python3 scripts/build_index.py || {
            print_color $YELLOW "⚠️  Index build failed, but continuing..."
        }
    fi
else
    print_color $GREEN "✅ Search indices found"
fi

# Check application health
print_color $YELLOW "🏥 Performing health checks..."

# Check if data file exists
if [ ! -f "data/alias_map.csv" ]; then
    print_color $YELLOW "⚠️  Ingredient alias map not found - some features may be limited"
else
    print_color $GREEN "✅ Ingredient alias map found"
fi

# Set Flask environment
export FLASK_ENV=development
export FLASK_APP=main.py

print_color $GREEN "🎉 Setup complete! Starting SkinScope AI..."
print_color $BLUE "================================"
print_color $BLUE "Application will be available at: http://localhost:5000"
print_color $BLUE "Press Ctrl+C to stop the server"
print_color $BLUE "================================"

# Start the application
python3 main.py
