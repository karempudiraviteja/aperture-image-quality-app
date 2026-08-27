import base64
import io
import json
import sys
import os
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
from inference import analyze_image  # noqa: E402

from .database import init_db, get_db, AnalysisResult
from .schemas import AnalysisResponse, AnalysisListItem, HealthResponse

APP_VERSION = "1.0.0"
MAX_FILE_SIZE_MB = 15
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}

app = FastAPI(
    title="Image Quality & Defect Detection API",
    version=APP_VERSION,
    description="Upload an image to get an automated visual-quality assessment.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    init_db()


def _make_thumbnail_b64(image_bytes, max_dim=200):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _row_to_response(row: AnalysisResult) -> dict:
    return {
        "id": row.id,
        "filename": row.filename,
        "created_at": row.created_at.isoformat(),
        "quality_score": row.quality_score,
        "quality_label": row.quality_label,
        "issues": json.loads(row.issues_json),
        "image_stats": json.loads(row.image_stats_json),
        "explainability": json.loads(row.explainability_json),
        "thumbnail_b64": row.thumbnail_b64,
    }


@app.get("/health", response_model=HealthResponse)
def health():
    model_ok = os.path.exists(
        os.path.join(os.path.dirname(__file__), "..", "ml", "model_artifacts", "issue_classifiers.joblib")
    )
    return {"status": "ok", "model_loaded": model_ok, "version": APP_VERSION}


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type '{file.content_type}'. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_FILE_SIZE_MB}MB limit.")

    try:
        result = analyze_image(contents)
    except ValueError as e:
        # Invalid / corrupt / unreadable image -> graceful 400, not a 500
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed unexpectedly: {e}")

    thumb = _make_thumbnail_b64(contents)

    row = AnalysisResult(
        filename=file.filename or "upload",
        quality_score=result["quality_score"],
        quality_label=result["quality_label"],
        issues_json=json.dumps(result["issues"]),
        image_stats_json=json.dumps(result["image_stats"]),
        explainability_json=json.dumps(result["explainability"]),
        thumbnail_b64=thumb,
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return _row_to_response(row)


@app.get("/api/results", response_model=list[AnalysisListItem])
def list_results(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    limit = max(1, min(limit, 200))
    rows = (
        db.query(AnalysisResult)
        .order_by(AnalysisResult.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "filename": r.filename,
            "created_at": r.created_at.isoformat(),
            "quality_score": r.quality_score,
            "quality_label": r.quality_label,
            "issue_count": len(json.loads(r.issues_json)),
            "thumbnail_b64": r.thumbnail_b64,
        }
        for r in rows
    ]


@app.get("/api/results/{result_id}", response_model=AnalysisResponse)
def get_result(result_id: int, db: Session = Depends(get_db)):
    row = db.query(AnalysisResult).filter(AnalysisResult.id == result_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No analysis result with id {result_id}.")
    return _row_to_response(row)


@app.delete("/api/results/{result_id}")
def delete_result(result_id: int, db: Session = Depends(get_db)):
    row = db.query(AnalysisResult).filter(AnalysisResult.id == result_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No analysis result with id {result_id}.")
    db.delete(row)
    db.commit()
    return {"deleted": result_id}
