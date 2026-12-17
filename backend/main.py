"""FastAPI production server for VigilDrive Driver Behavior Classification & XAI."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.schemas import (
    BatchFramePrediction,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    SampleItem,
)
from backend.services.inference import VigilDriveInferenceEngine
from backend.services.samples import list_samples, resolve_sample_path
from ml.config import (
    CLASS_METADATA_PATH,
    METRICS_PATH,
    SPLIT_MANIFEST_PATH,
)

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

engine: VigilDriveInferenceEngine | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    engine = VigilDriveInferenceEngine()
    yield
    engine = None


app = FastAPI(
    title="VigilDrive Inference & Telemetry API",
    version="2.0.0",
    description="10-class driver distraction recognition with calibrated SOTA ensemble & Grad-CAM++ XAI.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_engine() -> VigilDriveInferenceEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine is initializing.")
    return engine


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    eng = _get_engine()
    return HealthResponse(
        status="ok",
        device=eng.device_label,
        cuda_available=eng.device.type == "cuda",
        active_ensemble=eng.ensemble_cfg["name"],
        member_count=len(eng.members),
        fast_model=eng.fast_member.backbone,
        gradcam_model=eng.gradcam_member.backbone,
        classes=10,
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metrics artifact not found.")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    class_meta = (
        json.loads(CLASS_METADATA_PATH.read_text(encoding="utf-8"))
        if CLASS_METADATA_PATH.exists()
        else {}
    )
    split_summary = {}
    if SPLIT_MANIFEST_PATH.exists():
        sm = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
        split_summary = {
            "raw_csv_rows": sm["raw_csv_rows"],
            "deduplicated_rows": sm["deduplicated_rows"],
            "train_count": sm["train_count"],
            "val_count": sm["val_count"],
            "train_drivers": sm["train_drivers"],
            "val_drivers": sm["val_drivers"],
            "val_class_counts": sm["val_class_counts"],
        }

    return ModelInfoResponse(
        champion=metrics["champion"],
        legacy_baseline=metrics.get("legacy_baseline"),
        ensemble_config=metrics["ensemble_config"],
        experiments=metrics["experiments"],
        class_metadata=class_meta,
        split_summary=split_summary,
    )


@app.get("/api/samples", response_model=list[SampleItem])
def get_samples() -> list[SampleItem]:
    return [SampleItem(**s) for s in list_samples()]


@app.get("/api/samples/{filename}")
def get_sample_image(filename: str) -> FileResponse:
    path = resolve_sample_path(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    mode: Literal["ensemble", "fast"] = Query("ensemble"),
    tta: bool = Query(False),
    gradcam: bool = Query(True),
) -> PredictionResponse:
    eng = _get_engine()
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 15 MB limit.")

    try:
        result = eng.predict(raw_bytes, mode=mode, tta=tta, gradcam=gradcam)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictionResponse(**result)


@app.post("/api/predict-batch", response_model=BatchPredictionResponse)
async def predict_batch(
    files: list[UploadFile] = File(...),
    mode: Literal["ensemble", "fast"] = Query("ensemble"),
    tta: bool = Query(False),
    gradcam: bool = Query(False),
) -> BatchPredictionResponse:
    eng = _get_engine()
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > 32:
        raise HTTPException(status_code=400, detail="Batch limit is 32 frames per request.")

    frames: list[BatchFramePrediction] = []
    risk_counts: Counter[str] = Counter({"Safe": 0, "Moderate": 0, "High": 0, "Critical": 0})
    distraction_counts: Counter[str] = Counter()
    total_latency = 0.0
    safe_count = 0

    for f in files:
        raw_bytes = await f.read()
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"{f.filename} exceeds 15 MB limit.")
        try:
            res = eng.predict(raw_bytes, mode=mode, tta=tta, gradcam=gradcam)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"{f.filename}: {exc}") from exc

        total_latency += res["latency_ms"]
        risk_counts[res["risk_tier"]] += 1
        if res["class_id"] == "c0":
            safe_count += 1
        else:
            distraction_counts[res["label"]] += 1

        frames.append(
            BatchFramePrediction(
                filename=f.filename or "frame.jpg",
                class_id=res["class_id"],
                label=res["label"],
                confidence=res["confidence"],
                risk_tier=res["risk_tier"],
                severity_score=res["severity_score"],
                latency_ms=res["latency_ms"],
                gradcam_base64=res["gradcam_base64"],
            )
        )

    total = len(frames)
    safety_score = round((safe_count / total) * 100.0, 1) if total > 0 else 0.0
    top_distraction = distraction_counts.most_common(1)[0][0] if distraction_counts else None

    return BatchPredictionResponse(
        total_frames=total,
        safe_count=safe_count,
        distracted_count=total - safe_count,
        safety_score=safety_score,
        top_distraction=top_distraction,
        risk_breakdown=dict(risk_counts),
        total_latency_ms=round(total_latency, 2),
        frames=frames,
    )
