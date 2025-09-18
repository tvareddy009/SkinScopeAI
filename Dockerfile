FROM python:3.11-slim

# System deps for OpenCV, Tesseract (used by upload OCR path), and SSL
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-eng \
    libgl1 libglib2.0-0 \
    curl ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . /app

# Ensure data dirs exist (these will also be mounted as volumes)
RUN mkdir -p uploads faiss_index research_papers

# Basic env
ENV PYTHONUNBUFFERED=1 \
    FLASK_ENV=production \
    PORT=5001

EXPOSE 5001

# Start the app (swap for gunicorn later if you like)
CMD ["python", "app.py"]
