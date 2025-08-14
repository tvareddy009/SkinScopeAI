import os
import logging
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename
import json
import uuid
from datetime import datetime
from PIL import Image
import cv2
import numpy as np
import pytesseract

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Create the Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_image(image_path):
    """Extract text from an image using OCR"""
    try:
        # Load image with OpenCV
        image = cv2.imread(image_path)
        if image is None:
            return ""
        
        # Convert to RGB (OpenCV uses BGR by default)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocessing for better OCR results
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray)
        
        # Apply adaptive thresholding to get better contrast
        thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        
        # Extract text using pytesseract
        extracted_text = pytesseract.image_to_string(thresh, config='--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789(),-. ')
        
        return extracted_text.strip()
        
    except Exception as e:
        logger.error(f"OCR extraction failed: {e}")
        return ""

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file"""
    try:
        import pymupdf as fitz
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip()
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        return ""

# Simple in-memory storage for demo
analysis_cache = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and OCR extraction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if not file or not file.filename:
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save the file temporarily
        filename = secure_filename(file.filename)
        temp_id = str(uuid.uuid4())
        file_path = os.path.join(UPLOAD_FOLDER, f"{temp_id}_{filename}")
        file.save(file_path)
        
        try:
            # Extract text based on file type
            file_ext = filename.rsplit('.', 1)[1].lower()
            extracted_text = ""
            
            if file_ext in ['png', 'jpg', 'jpeg']:
                extracted_text = extract_text_from_image(file_path)
            elif file_ext == 'pdf':
                extracted_text = extract_text_from_pdf(file_path)
            
            # Clean up the temporary file
            os.remove(file_path)
            
            if not extracted_text:
                return jsonify({'error': 'No text could be extracted from the file'}), 400
            
            return jsonify({
                'text': extracted_text,
                'message': f'Successfully extracted text from {file_ext.upper()}'
            })
            
        except Exception as e:
            # Clean up the temporary file
            if os.path.exists(file_path):
                os.remove(file_path)
            logger.error(f"Text extraction failed: {e}")
            return jsonify({'error': f'Text extraction failed: {str(e)}'}), 500
            
    except Exception as e:
        logger.error(f"Upload error: {e}")
        return jsonify({'error': 'Upload failed'}), 500

@app.route('/analyze', methods=['POST'])
def analyze_ingredients():
    try:
        request_id = str(uuid.uuid4())
        
        # Get ingredients text
        ingredients_text = request.form.get('ingredients', '').strip()
        
        # Handle file upload and text extraction
        uploaded_file = None
        extracted_text = ""
        if 'file' in request.files:
            file = request.files['file']
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                if filename:
                    file_path = os.path.join(UPLOAD_FOLDER, f"{request_id}_{filename}")
                    file.save(file_path)
                    uploaded_file = file_path
                    
                    # Extract text based on file type
                    file_ext = filename.rsplit('.', 1)[1].lower()
                    if file_ext in ['png', 'jpg', 'jpeg']:
                        extracted_text = extract_text_from_image(file_path)
                        logger.info(f"Extracted text from image: {extracted_text[:100]}...")
                    elif file_ext == 'pdf':
                        extracted_text = extract_text_from_pdf(file_path)
                        logger.info(f"Extracted text from PDF: {extracted_text[:100]}...")
        
        # Combine manual ingredients with extracted text
        final_ingredients = ingredients_text
        if extracted_text:
            if final_ingredients:
                final_ingredients += f"\n\nExtracted from file:\n{extracted_text}"
            else:
                final_ingredients = extracted_text
        
        if not final_ingredients:
            return jsonify({'error': 'Please provide ingredients text or upload a file with readable text'}), 400
        
        # Store request for SSE streaming
        analysis_cache[request_id] = {
            'status': 'processing',
            'progress': 0,
            'messages': [],
            'result': None,
            'ingredients_text': final_ingredients,
            'extracted_text': extracted_text,
            'uploaded_file': uploaded_file
        }
        
        # Return request ID for SSE tracking
        return jsonify({'request_id': request_id})
        
    except Exception as e:
        logger.error(f"Error in analyze_ingredients: {e}")
        return jsonify({'error': 'Analysis failed'}), 500

@app.route('/stream/<request_id>')
def stream_analysis(request_id):
    def generate():
        try:
            if request_id not in analysis_cache:
                yield f"data: {json.dumps({'error': 'Invalid request ID'})}\n\n"
                return
            
            # Simulate analysis progress
            cache = analysis_cache[request_id]
            
            # Progress updates
            progress_steps = [
                (10, "Initializing analysis..."),
                (25, "Processing ingredients..."),
                (50, "Analyzing safety profiles..."),
                (75, "Generating recommendations..."),
                (100, "Analysis complete!")
            ]
            
            for progress, message in progress_steps:
                cache['progress'] = progress
                cache['messages'].append(message)
                
                yield f"data: {json.dumps({'progress': progress, 'message': message})}\n\n"
                
                # Simulate processing time
                import time
                time.sleep(0.5)
            
            # Get the actual ingredients from cache
            ingredients_text = analysis_cache[request_id].get('ingredients_text', '')
            
            # Use OpenAI to analyze the ingredients
            try:
                from openai import OpenAI
                
                openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
                
                prompt = f"""Analyze the following skincare ingredients for safety and provide a detailed assessment:

Ingredients: {ingredients_text}

Provide a comprehensive analysis in JSON format with:
1. overall_safety: "SAFE", "MODERATE", or "CAUTION"
2. risk_score: number from 1-10 (1=very safe, 10=high risk)
3. ingredients_analyzed: array of objects with name, safety_rating (1-10), concerns array, benefits array
4. recommendations: array of safety recommendations
5. analysis_timestamp: current timestamp

Focus on evidence-based safety information for skincare products."""

                response = openai_client.chat.completions.create(
                    model="gpt-4o",  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024. do not change this unless explicitly requested by the user
                    messages=[
                        {"role": "system", "content": "You are a skincare ingredient safety expert. Provide accurate, evidence-based analysis in valid JSON format."},
                        {"role": "user", "content": prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1
                )
                
                import json as json_module
                ai_result = json_module.loads(response.choices[0].message.content)
                ai_result['analysis_timestamp'] = datetime.now().isoformat()
                
            except Exception as e:
                logger.error(f"OpenAI analysis failed: {e}")
                # Fallback to basic analysis
                ai_result = {
                    'overall_safety': 'MODERATE',
                    'risk_score': 5.0,
                    'ingredients_analyzed': [
                        {
                            'name': ingredient.strip(),
                            'safety_rating': 7,
                            'concerns': ['Requires further research'],
                            'benefits': ['Common cosmetic ingredient']
                        }
                        for ingredient in ingredients_text.split(',')[:5]  # Limit to first 5
                    ],
                    'recommendations': [
                        'Patch test recommended before use',
                        'Consult dermatologist if you have sensitive skin'
                    ],
                    'analysis_timestamp': datetime.now().isoformat(),
                    'note': 'Analysis generated with limited data due to API unavailability'
                }
            
            cache['result'] = ai_result
            cache['status'] = 'completed'
            
            yield f"data: {json.dumps({'result': ai_result, 'status': 'completed'})}\n\n"
            
        except Exception as e:
            logger.error(f"Error in stream_analysis: {e}")
            yield f"data: {json.dumps({'error': 'Streaming failed'})}\n\n"
    
    return Response(generate(), mimetype='text/event-stream')

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)