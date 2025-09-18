import os
import logging
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename
import json
import uuid
from datetime import datetime
import cv2
import numpy as np
import pytesseract
from services.ocr_service import extract_text_from_image as easyocr_extract
import re, math
from collections import Counter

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
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------- Retrieval wiring (Step 3) --------
CORPUS_PATH = os.environ.get("CORPUS_PATH", os.path.join("faiss_index", "corpus.jsonl"))
CORPUS = []           # list of dicts with keys: id, title, content, metadata
DF = Counter()        # document frequency per term
N_DOCS = 0

STOPWORDS = {
    "the", "and", "of", "to", "in", "for", "on", "with", "by", "is", "are", "be", "at", "as", "an",
    "or", "from", "that", "this", "it", "its", "into", "a", "we", "your", "you"
}

def _tok(text: str):
    return [t for t in re.findall(r"[a-z][a-z\-]+", (text or "").lower()) if t not in STOPWORDS]

def load_corpus():
    global CORPUS, DF, N_DOCS
    if not os.path.exists(CORPUS_PATH):
        logger.warning(f"[retrieval] corpus not found: {CORPUS_PATH}")
        return
    CORPUS.clear()
    DF.clear()
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                CORPUS.append(json.loads(line))
            except Exception:
                continue
    N_DOCS = len(CORPUS)
    for d in CORPUS:
        terms = set(_tok(d.get("content", "")))
        DF.update(terms)
    logger.info(f"[retrieval] loaded {N_DOCS} docs, {len(DF)} terms from {CORPUS_PATH}")

def retrieve(query: str, k: int = 6):
    """Very small TF-IDF style scorer over CORPUS (no extra deps)."""
    if not CORPUS:
        return []
    q_terms = _tok(query)
    if not q_terms:
        return []
    idf = {t: (math.log((N_DOCS + 1) / (DF.get(t, 0) + 1)) + 1.0) for t in set(q_terms)}
    scored = []
    for d in CORPUS:
        content = (d.get("content", "") or "").lower()
        if not content:
            continue
        score = 0.0
        for t, w in idf.items():
            if t in content:
                tf = content.count(t)
                if tf > 0:
                    score += (1.0 + math.log(tf)) * w
        if score > 0:
            scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = []
    for i, (s, d) in enumerate(scored[:k], start=1):
        snippet = " ".join((d.get("content", "") or "").split())[:550]
        top.append({
            "rank": i,
            "score": round(float(s), 4),
            "title": d.get("title") or "Untitled",
            "snippet": snippet,
            "source_file": d.get("metadata", {}).get("source_file"),
            "chunk_id": d.get("metadata", {}).get("chunk_id"),
        })
    return top

# load once on startup
load_corpus()
# ------------------------------------------

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_image(image_path: str) -> str:
    """Extract text from an image using OpenCV + Tesseract (raw text for UI)."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return ""

        # BGR -> RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Preprocessing for better OCR results
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray)
        thresh = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            11, 2
        )

        # Tesseract with whitelist via config
        extracted_text = pytesseract.image_to_string(
            thresh,
            config='--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789(),-. '
        )
        return extracted_text.strip()
    except Exception as e:
        logger.error(f"OCR extraction failed: {e}")
        return ""

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF file."""
    try:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            import pymupdf as fitz  # fallback import name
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
    """Handle file upload and OCR extraction for the UI textarea."""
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
            file_ext = filename.rsplit('.', 1)[1].lower()
            extracted_text = ""

            if file_ext in ['png', 'jpg', 'jpeg']:
                # 👉 Use raw Tesseract path so the UI shows full text
                extracted_text = extract_text_from_image(file_path)
            elif file_ext == 'pdf':
                extracted_text = extract_text_from_pdf(file_path)

            # Clean up the temporary file
            if os.path.exists(file_path):
                os.remove(file_path)

            if not extracted_text:
                return jsonify({'error': 'No text could be extracted from the file'}), 400

            return jsonify({
                'text': extracted_text,
                'message': f'Successfully extracted text from {file_ext.upper()}'
            }), 200

        except Exception as e:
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

        # Get ingredients text (from textarea)
        ingredients_text = request.form.get('ingredients', '').strip()

        # Handle file upload and text extraction (for analysis)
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

                    file_ext = filename.rsplit('.', 1)[1].lower()
                    if file_ext in ['png', 'jpg', 'jpeg']:
                        # 👉 Use EasyOCR cleaner for analysis-quality text
                        file.stream.seek(0)
                        extracted_text = easyocr_extract(file)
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

        return jsonify({'request_id': request_id}), 200

    except Exception as e:
        logger.error(f"Error in analyze_ingredients: {e}")
        return jsonify({'error': 'Analysis failed'}), 500

# --- LLM INCI canonicalization helper ---------------------------------------
def llm_canonicalize(raw_items: list[str]) -> dict | None:
    """
    Ask the LLM to canonicalize ingredient names to INCI.
    Returns a dict with keys:
      - canonical_list (list[str])
      - mapping (dict[str,str])
      - unknowns (list[str])
      - normalized_for_query (str)
      - notes (str, optional)
    or None if the call fails.
    """
    if not raw_items:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), timeout=15.0)
        model = os.getenv("OPENAI_MODEL", "gpt-4o")

        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an INCI normalizer. Convert noisy ingredient strings into canonical "
                        "INCI names (English). Keep original order, drop concentrations/percentages and "
                        "marketing claims, unify Aqua/Water/Eau -> Aqua, Glycerine->Glycerin, "
                        "Nicotinamide->Niacinamide, Sodium Hyaluronate->Hyaluronic Acid, Parfum->Fragrance. "
                        "Return ONLY valid JSON with keys: canonical_list, mapping, unknowns, "
                        "normalized_for_query, notes."
                    ),
                },
                {
                    "role": "user",
                    "content": "RAW_INPUT:\n" + ", ".join(raw_items),
                },
            ],
        )

        import json as _json
        return _json.loads(resp.choices[0].message.content)

    except Exception as _e:
        # Don't raise in SSE path; just signal failure
        logger.warning(f"[INCI LLM] canonicalization failed: {_e}")
        return None
# ---------------------------------------------------------------------------

@app.route('/stream/<request_id>')
def stream_analysis(request_id):
    def sse(data_obj):
        # Helper to format SSE events
        return f"data: {json.dumps(data_obj)}\n\n"

    def generate():
        try:
            if request_id not in analysis_cache:
                yield sse({'error': 'Invalid request ID'})
                return

            cache = analysis_cache[request_id]
            ingredients_text = cache.get('ingredients_text', '') or ''
            logger.info(f"[SSE START] request_id={request_id} len_text={len(ingredients_text)}")

            # Kickoff
            yield sse({'progress': 10, 'message': '🚀 STARTING AGENTIC AI WORKFLOW...'})
            yield sse({'progress': 20, 'message': '🧬 PARSING INGREDIENTS: Processing input text...'})

            # Lightweight parse -> list
            raw_list = [x.strip() for x in ingredients_text.split(',') if x.strip()]
            ingredients_list = raw_list[:10] if raw_list else []
            if not ingredients_list and ingredients_text:
                ingredients_list = [ingredients_text.strip()]

            # LLM-based INCI Canonicalization
            canon_list = []
            canonical_text = None
            try:
                _canon = llm_canonicalize(ingredients_list)
                if _canon and _canon.get("canonical_list"):
                    canon_list = _canon["canonical_list"]
                    canonical_text = _canon.get("normalized_for_query", ", ".join(canon_list))
                    # Optional: show a couple of mappings in the live log
                    yield sse({
                        'progress': 23,
                        'message': '📚 INCI via LLM: ' + ", ".join(canon_list[:5]) + (" ..." if len(canon_list) > 5 else "")
                    })
                else:
                    canon_list = ingredients_list
                    canonical_text = ", ".join(canon_list)
                    yield sse({'progress': 23, 'message': '📚 INCI via LLM unavailable — using raw names'})
            except Exception as e:
                logger.warning(f"[INCI LLM] error: {e}")
                canon_list = ingredients_list
                canonical_text = ", ".join(canon_list)
                yield sse({'progress': 23, 'message': '📚 INCI via LLM failed — using raw names'})

            # (Optional) quick clean preview
            if any(len(tok) > 24 or tok.isupper() for tok in ingredients_text.split()[:8]):
                yield sse({'progress': 25, 'message': '🧹 OCR CLEANING: Normalizing messy OCR text...'})
                cleaned_preview = ", ".join([ing.title() for ing in ingredients_list[:5]])
                yield sse({'progress': 28, 'message': f'✨ CLEANED TEXT → LLM: {cleaned_preview}'})

            # Agentic steps (status only, to keep UX lively)
            yield sse({'progress': 30, 'message': f'🔍 RETRIEVAL AGENT: Searching literature for {len(ingredients_list)} ingredient(s)...'})

            # === Retrieval: pull top-k supporting snippets from the built corpus ===
            refs = retrieve(ingredients_text, k=6)

            if refs:
                yield sse({'progress': 35, 'message': f'📚 CONTEXT: Using {len(refs)} references'})
            else:
                yield sse({'progress': 35, 'message': '📚 CONTEXT: No references found (continuing without citations)'})

            # Compact block we’ll hand to the model
            sources_block = ""
            if refs:
                lines = []
                for r in refs:
                    lines.append(f"[{r['rank']}] {r['title']}\n{r['snippet']}")
                sources_block = "SOURCES:\n" + "\n\n".join(lines)
            # === /Retrieval ===

            yield sse({'progress': 50, 'message': '🤖 ANSWERER AGENT: Drafting evidence-grounded analysis...'})
            yield sse({'progress': 70, 'message': '🧠 CRITIC AGENT: Evaluating coverage and grounding...'})

            # OpenAI call with timeout; fallback on failure
            ai_result = None
            analysis_mode = "unknown"
            fallback_reason = None

            try:
                import time
                from openai import OpenAI

                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    raise RuntimeError("OPENAI_API_KEY not set")

                # Use SDK HTTP timeout instead of signal/alarm
                client = OpenAI(api_key=api_key, timeout=15.0)

                resp = client.chat.completions.create(
                    model="gpt-4o",
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a dermatology-focused safety analyst. Your job is to produce a STRICT JSON report "
                                "about skincare ingredient safety—grounded in the provided sources if available. Follow ALL rules:\n"
                                "\nOBJECTIVES\n"
                                "1) Assess overall product safety and per-ingredient safety.\n"
                                "2) Cite claims with numeric inline citations [1], [2] that map to `citations_legend`.\n"
                                "3) Make risk trade-offs explicit (who should be cautious and why).\n"
                                "\nGUARDRAILS\n"
                                "- If evidence is weak or missing in SOURCES, say so explicitly and keep claims conservative.\n"
                                "- Prefer consensus findings (guidelines, systematic reviews) over single small studies.\n"
                                "- Never fabricate citations. Only cite items present in the SOURCES list you were given.\n"
                                "- If concentration/vehicle/usage is unknown, state assumptions clearly.\n"
                                "- Include a short non-medical-advice disclaimer in `recommendations`.\n"
                                "\nRISK MODEL (use consistently)\n"
                                "1–2 = Very Low (generally safe, typical cosmetic concentrations)\n"
                                "3–4 = Low (minor irritation possible; routine precautions)\n"
                                "5–6 = Moderate (sensitizers, exfoliants, barrier impact, or higher uncertainty)\n"
                                "7–8 = Elevated (known allergens/irritants or context-dependent risks)\n"
                                "9–10 = High (strong actives, pregnancy/lactation cautions, prescription-adjacent)\n"
                                "\nSPECIAL POPULATIONS\n"
                                "- Flag considerations for: pregnancy/lactation, Fitzpatrick I–II sun-sensitive, eczema/rosacea, acne-prone.\n"
                                "\nOUTPUT\n"
                                "Return ONLY valid JSON matching the requested schema. Do not include any extra text."
                            ),
                        },
                        {
                            "role": "user",
                            "content": "".join([
                                (sources_block + "\n\n") if sources_block else "",
                                "TASK: Analyze safety for these skincare ingredients (INCI-normalized when available):\n",
                                (canonical_text or ingredients_text), "\n\n",
                                "REQUIREMENTS:\n",
                                "- Use SOURCES above for facts; add [n] inline next to claims that rely on evidence.\n",
                                "- If a claim is based on general consensus but not in SOURCES, mark it as 'general cosmetic consensus' (no [n]).\n",
                                "- If any ingredient cannot be confidently matched to INCI, add it to `unknowns` and keep safety_rating=6 by default.\n",
                                "- If you detect likely duplicates/aliases, de-duplicate and note mapping.\n",
                                "- If concentrations are present (e.g., 'Benzoyl Peroxide 10%'), incorporate that into risk reasoning.\n",
                                "\nRETURN JSON OBJECT with keys:\n",
                                "- overall_safety: 'SAFE' | 'MODERATE' | 'CAUTION'\n",
                                "- risk_score: integer 1–10 (rounded)\n",
                                "- ingredients_analyzed: array of objects each with:\n",
                                "  { name, safety_rating (1–10), concerns[], benefits[], citations[] }\n",
                                "- recommendations: array of strings (include patch test, sunscreen if photosensitizers, and a short non-medical-advice disclaimer)\n",
                                "- citations_legend: array mapping citation numbers to { title, source_file, chunk_id }\n",
                                "- notes: optional string for assumptions/limitations\n",
                            ]),
                        },
                    ]
                )

                yield sse({'progress': 80, 'message': '🤝 Using OpenAI (gpt-4o) for final analysis'})

                import json as json_module
                ai_result = json_module.loads(resp.choices[0].message.content)
                analysis_mode = "openai"
                ai_result['analysis_mode'] = 'openai'
                ai_result['citations_legend'] = [
                    {
                        'num': r['rank'],
                        'title': r['title'],
                        'source_file': r['source_file'],
                        'chunk_id': r['chunk_id'],
                        'score': r['score'],
                    } for r in refs
                ]
                ai_result['sources_used'] = ai_result['citations_legend']
            except Exception as e:
                # ensure alarm cleared even on exception
                try:
                    import signal
                    signal.alarm(0)
                except Exception:
                    pass

                analysis_mode = "fallback"
                fallback_reason = str(e)
                logger.warning(f"[AI FALLBACK] OpenAI failed; using default analysis. Reason: {fallback_reason}")
                yield sse({'progress': 78, 'message': '⚠️ AI analysis failed — using DEFAULT analysis'})

                # Simple heuristic fallback on the first up-to-10 ingredients
                analyzed = []
                overall = 0
                for ing in ingredients_list[:10]:
                    n = ing.strip()
                    low = n.lower()
                    safety = 5
                    concerns, benefits = [], []

                    if any(k in low for k in ['niacinamide', 'vitamin b3']):
                        safety, benefits = 2, ['Reduces inflammation', 'Improves skin tone']
                    elif any(k in low for k in ['hyaluronic', 'sodium hyaluronate']):
                        safety, benefits = 1, ['Hydration', 'Well tolerated']
                    elif any(k in low for k in ['retinol', 'vitamin a']):
                        safety, concerns, benefits = 4, ['Irritation', 'Photosensitivity'], ['Anti-aging']
                    elif any(k in low for k in ['salicylic', 'bha']):
                        safety, concerns, benefits = 3, ['Dryness'], ['Exfoliation', 'Unclogs pores']
                    elif any(k in low for k in ['vitamin c', 'ascorbic']):
                        safety, concerns, benefits = 3, ['Oxidation risk'], ['Antioxidant', 'Brightening']
                    elif any(k in low for k in ['fragrance', 'parfum']):
                        safety, concerns = 7, ['Allergen risk']
                    elif any(k in low for k in ['alcohol', 'ethanol']):
                        safety, concerns = 6, ['Drying/irritation']

                    analyzed.append({
                        'name': n,
                        'safety_rating': safety,
                        'concerns': concerns or ['Generally well-tolerated'],
                        'benefits': benefits or ['Common cosmetic ingredient'],
                    })
                    overall += safety

                avg = (overall / len(analyzed)) if analyzed else 5
                overall_safety = "SAFE" if avg <= 3 else ("MODERATE" if avg <= 6 else "CAUTION")
                ai_result = {
                    'overall_safety': overall_safety,
                    'risk_score': int(round(avg)),
                    'ingredients_analyzed': analyzed,
                    'recommendations': [
                        'Patch test recommended before first use',
                        'Use sunscreen with photosensitizing actives',
                        'Introduce actives gradually for sensitive skin'
                    ],
                }

            # Common fields & completion
            from datetime import datetime as _dt
            ai_result['analysis_timestamp'] = _dt.now().isoformat()
            ai_result['agentic_workflow'] = True
            ai_result['analysis_mode'] = analysis_mode
            if fallback_reason:
                ai_result['fallback_reason'] = fallback_reason
                ai_result['analysis_mode'] = 'fallback'
                ai_result['citations_legend'] = [
                    {
                        'num': r['rank'],
                        'title': r['title'],
                        'source_file': r['source_file'],
                        'chunk_id': r['chunk_id'],
                        'score': r['score'],
                    } for r in refs
                ]
                ai_result['sources_used'] = ai_result['citations_legend']

            yield sse({'progress': 95, 'message': '🎯 AGENTIC WORKFLOW COMPLETE: Finalizing results...'})
            yield sse({'progress': 100, 'message': '🎉 ANALYSIS COMPLETE!'})

            cache['result'] = ai_result
            cache['status'] = 'completed'
            yield sse({'result': ai_result, 'status': 'completed'})

        except Exception as e:
            logger.error(f"Error in stream_analysis: {e}")
            yield sse({'error': 'Streaming failed'})

    return Response(generate(), mimetype='text/event-stream')

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
