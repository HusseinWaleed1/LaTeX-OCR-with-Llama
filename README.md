# Math LaTeX OCR
Extract LaTeX code from images of mathematical equations using **Pix2Tex** + **OpenCV** — served via a clean FastAPI backend.



> Test images are in the `test/` folder  
> Upload an image containing a math equation → get the raw LaTeX code + rendered equation instantly.

---

## Features

- Upload JPG / PNG / WEBP images of math equations
- **OpenCV preprocessing pipeline** — denoising, adaptive threshold, auto-crop
- Extracts raw LaTeX code using **Pix2Tex (LatexOCR)**
- Renders the extracted equation live in the browser via **MathJax**
- Multi-image support — process several equations at once
- ✓ / ✗ status indicator per image after extraction
- Dark / Light mode toggle
- Runs fully **offline** — no API keys needed

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | [Python 3.10+](https://www.python.org/) |
| Backend | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| Image Preprocessing | [OpenCV](https://opencv.org/) |
| OCR Model | [Pix2Tex](https://github.com/lukas-blecher/LaTeX-OCR) |
| Frontend | Vanilla JS + [MathJax](https://www.mathjax.org/) |

---

## Pipeline

```
Image Upload → OpenCV Preprocess → Pix2Tex Model → LaTeX Output
```

**Preprocessing steps:**
1. Grayscale conversion  
2. Denoise (`fastNlMeansDenoising`)  
3. Adaptive threshold — handles uneven lighting  
4. Auto-crop whitespace  
5. Padding before model inference  

---

## Requirements

- Python 3.10+
- pip

---

## Setup

**1. Clone the repo and create a virtual environment:**

```bash
git clone https://github.com/YOUR_USERNAME/math-latex-ocr.git
cd math-latex-ocr
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**2. Install dependencies:**

```bash
pip install -r requirements.txt
```

> First run will download the Pix2Tex model weights (~1 GB).

**3. Run the server:**

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

---

## Usage

1. Open the app in your browser at `http://localhost:8000`
2. Drop one or more math equation images into the upload zone
3. Click **Extract LaTeX**
4. View the extracted LaTeX code and the rendered equation per image

---

## API

### `POST /ocr`

**Request:** `multipart/form-data`, field `file` (PNG / JPEG / WEBP, max 10 MB)

**Response:**
```json
{
  "latex": "\\frac{d}{dx}\\left(x^n\\right) = nx^{n-1}",
  "processing_time_ms": 843
}
```

**Example with curl:**
```bash
curl -X POST http://localhost:8000/ocr \
     -F "file=@equation.png"
```

### `GET /health`

```json
{ "status": "ok", "model_loaded": true }
```

---

## Project Structure

```
math-latex-ocr/
├── app.py              ← FastAPI app + OpenCV preprocessing pipeline
├── index.html          ← Frontend (drag & drop UI + MathJax preview)
├── requirements.txt
├── README.md
└── test/               ← Sample equation images for testing
```

---

Made by **HUSSEIN WALEED** — AI Engineer 
