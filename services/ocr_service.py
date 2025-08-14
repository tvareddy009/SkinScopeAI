# services/ocr_service.py
from __future__ import annotations
import numpy as np, cv2, easyocr

# Initialize once (CPU)
_reader = easyocr.Reader(['en'], gpu=False)

def extract_text_from_image(file_storage) -> str:
    """
    Accepts a Flask/Werkzeug FileStorage or any file-like object with .read().
    Returns newline-joined text from EasyOCR.
    """
    data = file_storage.read()
    img = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    # simple cleanup
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # paragraph-level text
    lines = _reader.readtext(gray, detail=0, paragraph=True)
    return "\n".join(lines)
