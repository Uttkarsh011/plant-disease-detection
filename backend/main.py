"""FastAPI backend for Plant Disease Detection."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ml_pipeline import DATASET_TRAIN_DIR, load_or_train_model, predict_from_bytes

MODEL_BUNDLE: dict[str, Any] = {}

SAMPLE_FILES = [
    {"id": "healthy-1", "label": "healthy", "title": "Healthy Leaf #1", "filename": "1.jpg"},
    {"id": "diseased-1", "label": "diseased", "title": "Leaf Spot #1", "filename": "1.jpg"},
    {"id": "healthy-2", "label": "healthy", "title": "Healthy Leaf #2", "filename": "10.jpg"},
    {"id": "diseased-2", "label": "diseased", "title": "Leaf Scab / Rot #2", "filename": "10.jpg"},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL_BUNDLE
    MODEL_BUNDLE = load_or_train_model()
    yield


app = FastAPI(title="Plant Disease Detection API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SamplePredictRequest(BaseModel):
    label: str
    filename: str


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": bool(MODEL_BUNDLE),
        "test_accuracy": MODEL_BUNDLE.get("test_accuracy"),
        "total_samples": MODEL_BUNDLE.get("total_samples"),
        "feature_count": MODEL_BUNDLE.get("feature_count"),
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    available = []
    for item in SAMPLE_FILES:
        file_path = DATASET_TRAIN_DIR / item["label"] / item["filename"]
        if file_path.exists():
            available.append(
                {
                    **item,
                    "image_url": f"/api/samples/{item['label']}/{item['filename']}",
                }
            )
    return {"samples": available}


@app.get("/api/samples/{label}/{filename}")
def get_sample_image(label: str, filename: str):
    if label not in {"healthy", "diseased"}:
        raise HTTPException(status_code=404, detail="Invalid sample category")
    safe_name = Path(filename).name
    file_path = DATASET_TRAIN_DIR / label / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(file_path)


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    if not MODEL_BUNDLE:
        raise HTTPException(status_code=503, detail="Model is still initializing")
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    try:
        result = predict_from_bytes(contents, MODEL_BUNDLE)
        result["filename"] = file.filename or "uploaded-leaf.jpg"
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict-sample")
def predict_sample(req: SamplePredictRequest) -> dict[str, Any]:
    if not MODEL_BUNDLE:
        raise HTTPException(status_code=503, detail="Model is still initializing")
    if req.label not in {"healthy", "diseased"}:
        raise HTTPException(status_code=400, detail="Invalid sample label")
    safe_name = Path(req.filename).name
    file_path = DATASET_TRAIN_DIR / req.label / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    result = predict_from_bytes(file_path.read_bytes(), MODEL_BUNDLE)
    result["filename"] = f"{req.label}/{safe_name}"
    return result
