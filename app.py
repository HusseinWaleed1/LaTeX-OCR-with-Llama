"""
Math Image → LaTeX OCR
Stack: FastAPI + Pix2Tex + OpenCV
"""

import io
import time
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pix2tex.cli import LatexOCR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Math LaTeX OCR API",
    description="Convert math images to LaTeX using Pix2Tex + OpenCV preprocessing",
    version="2.0.0",
)

# Mount static files
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ---------------------------------------------------------------------------
# Load model once at startup
# ---------------------------------------------------------------------------
logger.info("Loading LatexOCR model …")
_model: LatexOCR | None = None


def get_model() -> LatexOCR:
    global _model
    if _model is None:
        _model = LatexOCR()
        logger.info("Model loaded ✓")
    return _model


# ---------------------------------------------------------------------------
# Image preprocessing pipeline (OpenCV)
# ---------------------------------------------------------------------------
def preprocess_image(pil_image: Image.Image) -> Image.Image:
    """
    Full preprocessing pipeline:
      1. Convert to grayscale
      2. Denoise (fastNlMeansDenoising)
      3. Adaptive threshold → clean binary image
      4. Auto-crop whitespace
      5. Add padding
      6. Return as RGB PIL image (Pix2Tex expects PIL)
    """
    # PIL → numpy BGR (OpenCV native format)
    img_np = np.array(pil_image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # 1. Grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)

    # 3. Adaptive threshold (handles uneven lighting)
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31, C=10,
    )

    # 4. Auto-crop: find bounding box of non-white pixels
    coords = cv2.findNonZero(cv2.bitwise_not(binary))
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 20
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(binary.shape[1], x + w + pad)
        y2 = min(binary.shape[0], y + h + pad)
        binary = binary[y1:y2, x1:x2]

    # 5. Back to PIL RGB (Pix2Tex needs RGB)
    result = Image.fromarray(binary).convert("RGB")
    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent / "templates" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/ocr", response_class=JSONResponse)
async def ocr_endpoint(file: UploadFile = File(...)):
    """
    POST /ocr
    Body: multipart/form-data  field=file  (image/png, image/jpeg)
    Returns: { "latex": "...", "processing_time_ms": 123 }
    """
    # Validate content type
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg", "image/webp"):
        raise HTTPException(status_code=415, detail="Only PNG / JPEG / WEBP images are accepted.")

    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:  # 10 MB guard
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB).")

    try:
        pil_image = Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {exc}")

    t0 = time.perf_counter()

    # Preprocess
    try:
        preprocessed = preprocess_image(pil_image)
    except Exception as exc:
        logger.warning("Preprocessing failed, using raw image: %s", exc)
        preprocessed = pil_image.convert("RGB")

    # Run model
    try:
        model = get_model()
        latex = model(preprocessed)
    except Exception as exc:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=500, detail=f"Model error: {exc}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    logger.info("OCR done in %d ms → %s", elapsed_ms, latex[:80])

    return {"latex": latex, "processing_time_ms": elapsed_ms}


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None}
