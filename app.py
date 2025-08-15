# app.py  — SkinScope AI (Flask + Agentic + RAG + OCR + SSE + Metrics)

import os, json, uuid, logging, time
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename

# --- Our project services / agents ---
from agents.orchestrator import analyze_ingredients
from services.schemas import AnalysisResponse
from services.ocr_service import extract_ingredients_from_image, extract_text_from_image
from services.retrieval.retrieval_service import build_indices, search_evidence
from services.ai_service import analyze_ingredient_safety

# Optional PDF text extraction (nice to have)
try:
    import pymupdf as fitz  # pip name: pymupdf
except Exception:
    fitz = None

# --- Metrics (Prometheus) ---
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("skinscope")

# --- Flask app ---
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")

# --- Config / uploads ---
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "pdf"}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Prometheus counters ---
REQ_COUNT = Counter("skinscope_requests_total", "Total requests", ["endpoint"])
REQ_LAT = Histogram("skinscope_request_latency_seconds", "Latency",
                    ["endpoint"])

# --- Build retrieval indices on boot (indexes research_papers/*.pdf) ---
try:
    chunks = build_indices()
    logger.info(f"Retrieval indices ready; chunks={chunks}")
except Exception as e:
    logger.warning(f"build_indices failed (continuing without RAG): {e}")


# --- Helpers ---
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(
        ".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _pdf_extract_text(pdf_path: str) -> str:
    if not fitz:
        return ""
    try:
        doc = fitz.open(pdf_path)
        txt = []
        for page in doc:
            txt.append(page.get_text())
        doc.close()
        return "\n".join(txt).strip()
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        return ""


# For SSE “jobs”
analysis_cache: dict[str, dict] = {}

# ---------- Routes ----------


@app.get("/")
def index():
    REQ_COUNT.labels("/").inc()
    return render_template("index.html")


@app.get("/healthz")
def healthz():
    REQ_COUNT.labels("/healthz").inc()
    return jsonify({"status": "ok", "ts": datetime.now().isoformat()})


@app.get("/health")
def health_alias():
    # keep your old path
    return healthz()


@app.get("/metrics")
def metrics():
    REQ_COUNT.labels("/metrics").inc()
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


# ---- Upload for OCR (image or webcam data_url) ----
@app.post("/upload")
def upload_file():
    """
    Accept either:
      - form file: 'file'
      - or 'data_url' (base64 image from webcam)
      - optional 'crop' as "x1,y1,x2,y2" or JSON dict
    Returns a rich OCR dict: {raw_text, clean_text, tokens, canonical, avg_conf, debug...}
    For PDFs we’ll return plain text (or ask to install pymupdf).
    """
    REQ_COUNT.labels("/upload").inc()
    with REQ_LAT.labels("/upload").time():
        file = request.files.get("file")
        data_url = request.form.get("data_url") or (
            request.json.get("data_url") if request.is_json else None)
        crop = request.form.get("crop") or (request.json.get("crop")
                                            if request.is_json else None)

        # Handle PDF path if provided as a file
        if file and file.filename and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            ext = filename.rsplit(".", 1)[1].lower()

            # Save temporarily if needed
            tmp_id = str(uuid.uuid4())
            tmp_path = os.path.join(UPLOAD_FOLDER, f"{tmp_id}_{filename}")
            file.save(tmp_path)

            try:
                if ext == "pdf":
                    if not fitz:
                        return jsonify({
                            "error":
                            "PDF OCR requires 'pymupdf' (pip install pymupdf)."
                        }), 400
                    txt = _pdf_extract_text(tmp_path)
                    if not txt:
                        return jsonify({
                            "error":
                            "No text could be extracted from the PDF."
                        }), 400
                    return jsonify({
                        "raw_text": txt,
                        "clean_text":
                        txt,  # leave untouched; user can paste/clean
                        "tokens": [],
                        "canonical": [],
                        "avg_conf": None,
                        "debug": {
                            "source": "pdf"
                        }
                    })
                else:
                    # Image OCR with timeout handling
                    try:
                        result = extract_ingredients_from_image(open(
                            tmp_path, "rb"),
                                                                crop=crop,
                                                                auto_dewarp=True)
                        return jsonify(result)
                    except Exception as e:
                        logger.error(f"OCR processing failed: {e}")
                        return jsonify({
                            "error": "OCR processing failed",
                            "detail": str(e),
                            "raw_text": "",
                            "clean_text": "",
                            "tokens": [],
                            "canonical": [],
                            "avg_conf": 0.0
                        }), 500
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

        # Else try webcam data URL
        if data_url:
            try:
                result = extract_ingredients_from_image(data_url,
                                                        crop=crop,
                                                        auto_dewarp=True)
                return jsonify(result)
            except Exception as e:
                logger.error(f"OCR processing failed for data URL: {e}")
                return jsonify({
                    "error": "OCR processing failed",
                    "detail": str(e),
                    "raw_text": "",
                    "clean_text": "",
                    "tokens": [],
                    "canonical": [],
                    "avg_conf": 0.0
                }), 500

        return jsonify(
            {"error":
             "Provide a file (png/jpg/jpeg/pdf) or a data_url image"}), 400


# ---- Create an analysis job (SSE will do the heavy lifting) ----
@app.post("/analyze")
def analyze_ingredients_route():
    """
    Accepts:
      - 'ingredients' (string)  OR
      - a file/data_url like /upload (we'll OCR and use that)
    Returns: {request_id}
    The SSE consumer connects to /stream/<request_id> to watch progress + get the final JSON.
    """
    REQ_COUNT.labels("/analyze").inc()
    with REQ_LAT.labels("/analyze").time():
        request_id = str(uuid.uuid4())
        ingredients_text = (request.form.get("ingredients") or "").strip()

        # Try to OCR if a file/data_url was sent here
        file = request.files.get("file")
        data_url = request.form.get("data_url") or (
            request.json.get("data_url") if request.is_json else None)
        crop = request.form.get("crop") or (request.json.get("crop")
                                            if request.is_json else None)

        extracted_text = ""
        tmp_path: Optional[str] = None

        try:
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                ext = filename.rsplit(".", 1)[1].lower()
                tmp_path = os.path.join(UPLOAD_FOLDER,
                                        f"{request_id}_{filename}")
                file.save(tmp_path)
                if ext == "pdf":
                    extracted_text = _pdf_extract_text(tmp_path)
                else:
                    ocr = extract_ingredients_from_image(open(tmp_path, "rb"),
                                                         crop=crop,
                                                         auto_dewarp=True)
                    extracted_text = ocr.get("clean_text") or ocr.get(
                        "raw_text") or ""

            elif data_url:
                ocr = extract_ingredients_from_image(data_url,
                                                     crop=crop,
                                                     auto_dewarp=True)
                extracted_text = ocr.get("clean_text") or ocr.get(
                    "raw_text") or ""
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

        # Combine manual + OCR
        final_ingredients = ingredients_text.strip()
        if extracted_text:
            final_ingredients = f"{final_ingredients}\n{extracted_text}".strip(
            )

        if not final_ingredients:
            return jsonify({
                "error":
                "Provide 'ingredients' text or a readable image/PDF"
            }), 400

        analysis_cache[request_id] = {
            "status": "processing",
            "progress": 0,
            "messages": [],
            "result": None,
            "ingredients_text": final_ingredients,
            "created_at": datetime.now().isoformat()
        }
        return jsonify({"request_id": request_id})


# ---- SSE streaming of the analysis job ----
@app.get("/stream/<request_id>")
def stream_analysis(request_id: str):
    REQ_COUNT.labels("/stream").inc()

    def generate():
        try:
            job = analysis_cache.get(request_id)
            if not job:
                yield "data: " + json.dumps({"error": "Invalid request ID"
                                             }) + "\n\n"
                return

            # Stage 1: start
            job["progress"] = 10
            job["messages"].append("Initializing analysis…")
            yield "data: " + json.dumps({
                "stage": "start",
                "progress": 10,
                "message": "Initializing analysis…"
            }) + "\n\n"
            time.sleep(0.2)

            # Stage 2: AI Safety Analysis (quick scoring)
            text = job["ingredients_text"]
            job["progress"] = 25
            job["messages"].append("Analyzing ingredient safety…")
            yield "data: " + json.dumps({
                "stage": "safety_analysis",
                "progress": 25,
                "message": "Analyzing ingredient safety…"
            }) + "\n\n"
            
            try:
                safety_result = analyze_ingredient_safety(text)
                job["safety_analysis"] = safety_result
                yield "data: " + json.dumps({
                    "stage": "safety_complete",
                    "progress": 40,
                    "safety_result": safety_result,
                    "message": f"Safety analysis complete - Overall score: {safety_result.get('overall_safety', 'N/A')}/10"
                }) + "\n\n"
            except Exception as e:
                logger.error(f"Safety analysis failed: {e}")
                yield "data: " + json.dumps({
                    "stage": "safety_complete",
                    "progress": 40,
                    "safety_result": {"error": "Safety analysis failed"},
                    "warning": str(e)
                }) + "\n\n"

            # Stage 3: quick retrieval peek (non-agentic)
            try:
                evidence = search_evidence(text, top_k=6)
                job["progress"] = 50
                job["messages"].append(
                    f"Retrieved {len(evidence)} evidence chunks")
                yield "data: " + json.dumps({
                    "stage": "retrieval",
                    "progress": 50,
                    "evidence_count": len(evidence)
                }) + "\n\n"
            except Exception as e:
                evidence = []
                yield "data: " + json.dumps({
                    "stage": "retrieval",
                    "progress": 50,
                    "evidence_count": 0,
                    "warning": str(e)
                }) + "\n\n"

            # Stage 4: agentic loop (Answer → Critic → optional Rewrite)
            yield "data: " + json.dumps({
                "stage": "agent",
                "progress": 70,
                "message": "Running comprehensive analysis"
            }) + "\n\n"
            res = analyze_ingredients(text,
                                      top_k=8,
                                      agentic=True,
                                      max_retries=2,
                                      threshold=0.75)

            # Validate strictly
            try:
                validated = AnalysisResponse.model_validate(res).model_dump()
            except Exception as e:
                validated = {
                    "warning": "schema_validation_failed",
                    "raw": res,
                    "error": str(e)
                }

            # Stage 4: finish
            job["result"] = validated
            job["status"] = "completed"
            job["progress"] = 100
            job["messages"].append("Analysis complete")
            yield "data: " + json.dumps({
                "stage": "done",
                "progress": 100,
                "result": validated,
                "status": "completed"
            }) + "\n\n"

        except Exception as e:
            logger.error(f"SSE error: {e}")
            yield "data: " + json.dumps({
                "error": "Streaming failed",
                "detail": str(e)
            }) + "\n\n"

    return Response(generate(), mimetype="text/event-stream")


# ---------- Entrypoint ----------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
