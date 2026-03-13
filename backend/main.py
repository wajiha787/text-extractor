import os
import io
import uuid
import json
import base64
import logging
from datetime import datetime
from typing import Optional, List
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import psycopg2
from psycopg2.extras import RealDictCursor
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DocScanner API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Database ──────────────────────────────────────────────────────────────────

def get_db():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "db"),
        port=os.getenv("DB_PORT", 5432),
        dbname=os.getenv("DB_NAME", "docscanner"),
        user=os.getenv("DB_USER", "scanner"),
        password=os.getenv("DB_PASS", "scanpass"),
        cursor_factory=RealDictCursor,
    )

def init_db():
    sql = """
    CREATE EXTENSION IF NOT EXISTS pg_trgm;

    CREATE TABLE IF NOT EXISTS documents (
        id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        filename    TEXT NOT NULL,
        file_size   INTEGER,
        mime_type   TEXT,
        category    TEXT NOT NULL DEFAULT 'uncategorized',
        confidence  FLOAT,
        page_count  INTEGER DEFAULT 1,
        language    TEXT DEFAULT 'eng',
        created_at  TIMESTAMPTZ DEFAULT NOW(),
        updated_at  TIMESTAMPTZ DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS extracted_text (
        id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
        page_num    INTEGER DEFAULT 1,
        raw_text    TEXT,
        word_count  INTEGER,
        char_count  INTEGER,
        created_at  TIMESTAMPTZ DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS document_metadata (
        id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
        key         TEXT NOT NULL,
        value       TEXT,
        created_at  TIMESTAMPTZ DEFAULT NOW()
    );

    CREATE INDEX IF NOT EXISTS idx_doc_category   ON documents(category);
    CREATE INDEX IF NOT EXISTS idx_doc_created    ON documents(created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_text_doc       ON extracted_text(document_id);
    CREATE INDEX IF NOT EXISTS idx_text_search    ON extracted_text USING gin(raw_text gin_trgm_ops);
    """
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"DB init error: {e}")
        conn.rollback()
    finally:
        conn.close()

# ── CV Processing ─────────────────────────────────────────────────────────────

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([
        [0, 0], [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

def detect_document_boundary(image_np):
    """Detect document edges and return warped (deskewed) image."""
    orig = image_np.copy()
    ratio = image_np.shape[0] / 500.0
    small = cv2.resize(image_np, (int(image_np.shape[1] / ratio), 500))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blur, 75, 200)

    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    screen_cnt = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            screen_cnt = approx
            break

    if screen_cnt is not None:
        warped = four_point_transform(orig, screen_cnt.reshape(4, 2) * ratio)
        return warped, True
    return orig, False

def preprocess_for_ocr(image_np):
    """Full preprocessing pipeline: denoise → deskew → threshold."""
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive threshold for uneven lighting
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Morphological cleanup
    kernel = np.ones((1, 1), np.uint8)
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Scale up for better OCR
    h, w = processed.shape
    if max(h, w) < 1200:
        scale = 1200 / max(h, w)
        processed = cv2.resize(processed, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_CUBIC)
    return processed

def run_ocr(image_np, lang="eng") -> dict:
    """Run Tesseract OCR and return text + confidence."""
    config = r'--oem 3 --psm 3'
    data = pytesseract.image_to_data(
        image_np, lang=lang, config=config,
        output_type=pytesseract.Output.DICT
    )
    confidences = [int(c) for c in data['conf'] if str(c).isdigit() and int(c) > 0]
    avg_conf = sum(confidences) / len(confidences) if confidences else 0

    text = pytesseract.image_to_string(image_np, lang=lang, config=config)
    return {"text": text.strip(), "confidence": round(avg_conf, 1)}

# ── Classification ────────────────────────────────────────────────────────────

CATEGORY_RULES = {
    "invoice":     r'\b(invoice|bill|payment due|amount due|total due|remittance|tax invoice)\b',
    "receipt":     r'\b(receipt|thank you for your purchase|items? purchased|subtotal|cashier)\b',
    "contract":    r'\b(agreement|contract|terms and conditions|party|whereas|herein|signatory|obligations)\b',
    "id_document": r'\b(passport|driver.?s? licen[cs]e|national id|date of birth|expiry date|issuing authority)\b',
    "resume":      r'\b(curriculum vitae|resume|work experience|education|skills|references|employment history)\b',
    "letter":      r'\b(dear |sincerely|yours truly|to whom it may concern|best regards|kind regards)\b',
    "report":      r'\b(executive summary|findings|recommendations|analysis|conclusion|methodology|appendix)\b',
    "form":        r'\b(please fill|form no|application form|signature|date of application|check all that apply)\b',
    "medical":     r'\b(patient|diagnosis|prescription|dosage|physician|hospital|laboratory|symptoms|treatment)\b',
    "legal":       r'\b(plaintiff|defendant|court|jurisdiction|statute|pursuant|affidavit|subpoena|deposition)\b',
}

def classify_document(text: str) -> str:
    lower = text.lower()
    scores = {}
    for cat, pattern in CATEGORY_RULES.items():
        matches = re.findall(pattern, lower, re.IGNORECASE)
        if matches:
            scores[cat] = len(matches)
    if not scores:
        return "general"
    return max(scores, key=scores.get)

def extract_metadata(text: str) -> dict:
    meta = {}
    # Dates
    date_pat = r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\w+ \d{1,2},? \d{4})\b'
    dates = re.findall(date_pat, text)
    if dates:
        meta["dates_found"] = ", ".join(set(dates[:5]))
    # Emails
    email_pat = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pat, text)
    if emails:
        meta["emails"] = ", ".join(set(emails[:3]))
    # Phone numbers
    phone_pat = r'\b(\+?1?\s?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})\b'
    phones = re.findall(phone_pat, text)
    if phones:
        meta["phones"] = ", ".join(set(phones[:3]))
    # Dollar amounts
    money_pat = r'\$[\d,]+(?:\.\d{2})?'
    amounts = re.findall(money_pat, text)
    if amounts:
        meta["amounts"] = ", ".join(set(amounts[:5]))
    return meta

# ── API Endpoints ─────────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    id: str
    filename: str
    category: str
    confidence: float
    snippet: str
    created_at: str

class DocumentResponse(BaseModel):
    id: str
    filename: str
    category: str
    confidence: float
    text: str
    word_count: int
    metadata: dict
    boundary_detected: bool
    created_at: str

@app.on_event("startup")
async def startup():
    init_db()

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}

@app.post("/scan", response_model=DocumentResponse)
async def scan_document(file: UploadFile = File(...)):
    """Upload an image, detect boundaries, run OCR, classify, store."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files are supported")

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not decode image")

    # CV pipeline
    warped, boundary_detected = detect_document_boundary(image)
    processed = preprocess_for_ocr(warped)

    # OCR
    ocr_result = run_ocr(processed)
    text = ocr_result["text"]
    confidence = ocr_result["confidence"]

    # Classification & metadata
    category = classify_document(text)
    meta = extract_metadata(text)
    word_count = len(text.split())

    # Persist
    conn = get_db()
    doc_id = str(uuid.uuid4())
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO documents (id, filename, file_size, mime_type, category, confidence)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (doc_id, file.filename, len(contents), file.content_type, category, confidence))

            cur.execute("""
                INSERT INTO extracted_text (document_id, raw_text, word_count, char_count)
                VALUES (%s, %s, %s, %s)
            """, (doc_id, text, word_count, len(text)))

            for k, v in meta.items():
                cur.execute("""
                    INSERT INTO document_metadata (document_id, key, value)
                    VALUES (%s, %s, %s)
                """, (doc_id, k, v))
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.error(f"DB error: {e}")
        raise HTTPException(500, f"Database error: {e}")
    finally:
        conn.close()

    return {
        "id": doc_id,
        "filename": file.filename,
        "category": category,
        "confidence": confidence,
        "text": text,
        "word_count": word_count,
        "metadata": meta,
        "boundary_detected": boundary_detected,
        "created_at": datetime.utcnow().isoformat(),
    }

@app.get("/documents")
def list_documents(
    category: Optional[str] = None,
    limit: int = Query(20, le=100),
    offset: int = 0
):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            if category:
                cur.execute("""
                    SELECT d.*, et.word_count, LEFT(et.raw_text, 200) AS snippet
                    FROM documents d
                    LEFT JOIN extracted_text et ON et.document_id = d.id
                    WHERE d.category = %s
                    ORDER BY d.created_at DESC LIMIT %s OFFSET %s
                """, (category, limit, offset))
            else:
                cur.execute("""
                    SELECT d.*, et.word_count, LEFT(et.raw_text, 200) AS snippet
                    FROM documents d
                    LEFT JOIN extracted_text et ON et.document_id = d.id
                    ORDER BY d.created_at DESC LIMIT %s OFFSET %s
                """, (limit, offset))
            rows = cur.fetchall()

            cur.execute("SELECT COUNT(*) AS total FROM documents" +
                        (" WHERE category=%s" if category else ""),
                        (category,) if category else ())
            total = cur.fetchone()["total"]
    finally:
        conn.close()
    return {"documents": [dict(r) for r in rows], "total": total}

@app.get("/documents/{doc_id}")
def get_document(doc_id: str):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM documents WHERE id=%s", (doc_id,))
            doc = cur.fetchone()
            if not doc:
                raise HTTPException(404, "Document not found")
            cur.execute("SELECT * FROM extracted_text WHERE document_id=%s ORDER BY page_num", (doc_id,))
            pages = cur.fetchall()
            cur.execute("SELECT key, value FROM document_metadata WHERE document_id=%s", (doc_id,))
            meta = {r["key"]: r["value"] for r in cur.fetchall()}
    finally:
        conn.close()
    return {"document": dict(doc), "pages": [dict(p) for p in pages], "metadata": meta}

@app.get("/search")
def search_documents(q: str = Query(..., min_length=2), limit: int = 20):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT d.id, d.filename, d.category, d.confidence, d.created_at,
                       ts_headline('english', et.raw_text, plainto_tsquery(%s),
                                   'MaxWords=30, MinWords=10') AS snippet,
                       similarity(et.raw_text, %s) AS score
                FROM documents d
                JOIN extracted_text et ON et.document_id = d.id
                WHERE et.raw_text %% %s
                ORDER BY score DESC
                LIMIT %s
            """, (q, q, q, limit))
            rows = cur.fetchall()
    finally:
        conn.close()
    return {"results": [dict(r) for r in rows], "query": q}

@app.get("/stats")
def get_stats():
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS total FROM documents")
            total = cur.fetchone()["total"]
            cur.execute("""
                SELECT category, COUNT(*) AS count, ROUND(AVG(confidence)::numeric,1) AS avg_conf
                FROM documents GROUP BY category ORDER BY count DESC
            """)
            by_cat = cur.fetchall()
            cur.execute("SELECT SUM(word_count) AS total_words FROM extracted_text")
            total_words = cur.fetchone()["total_words"] or 0
    finally:
        conn.close()
    return {"total_documents": total, "total_words": total_words,
            "by_category": [dict(r) for r in by_cat]}

@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id=%s RETURNING id", (doc_id,))
            if not cur.fetchone():
                raise HTTPException(404, "Document not found")
        conn.commit()
    finally:
        conn.close()
    return {"deleted": doc_id}