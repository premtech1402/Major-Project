from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .model_loader import ModelBundle, get_model_bundle
    from .predict import CrackDetectionService
except ImportError:
    from backend.model_loader import ModelBundle, get_model_bundle
    from backend.predict import CrackDetectionService


APP_TITLE = "AI Structural Crack Detection API"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
logger = logging.getLogger(__name__)

app = FastAPI(
    title=APP_TITLE,
    description="FastAPI backend for ResU-Net crack segmentation and visualization.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_bundle: ModelBundle | None = None
predictor: CrackDetectionService | None = None


def _upload_looks_like_supported_image(file: UploadFile) -> bool:
    content_type = (file.content_type or "").lower()
    suffix = Path(file.filename or "").suffix.lower()
    return content_type.startswith("image/") or suffix in ALLOWED_IMAGE_EXTENSIONS


def bootstrap_services() -> None:
    global model_bundle, predictor

    if predictor is None:
        model_bundle = get_model_bundle(auto_build=True)
        predictor = CrackDetectionService(model_bundle=model_bundle)


bootstrap_services()


@app.on_event("startup")
async def on_startup() -> None:
    bootstrap_services()


@app.get("/api")
async def api_root() -> dict:
    return {
        "name": APP_TITLE,
        "version": "2.0.0",
        "docs": "/docs",
        "frontend": "/app/",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/app/")


@app.get("/app", include_in_schema=False)
async def app_redirect():
    return RedirectResponse(url="/app/")


@app.get("/health")
async def health() -> dict:
    bootstrap_services()
    assert model_bundle is not None

    return {
        "status": "ok",
        "service": APP_TITLE,
        "model_backend": model_bundle.backend,
        "model_status": model_bundle.status,
        "model_ready": model_bundle.ready_for_inference,
        "message": "Segmentation pipeline ready for crack analysis and overlay generation.",
        "model_artifact": str(model_bundle.model_path.relative_to(PROJECT_ROOT)),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    sensitivity: str = Form("auto"),
) -> dict:
    bootstrap_services()

    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service is not ready.",
        )

    if not _upload_looks_like_supported_image(file):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a supported image file in JPG, JPEG, PNG, WEBP, or AVIF format.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image is too large. Please upload a file smaller than 15 MB.",
        )

    sensitivity = sensitivity.lower().strip()
    if sensitivity not in {"auto", "precise", "balanced", "faint"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid sensitivity. Use auto, precise, balanced, or faint.",
        )

    started_at = time.perf_counter()
    try:
        result = predictor.predict(image_bytes, sensitivity=sensitivity)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction pipeline failed for upload '%s'.", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an internal processing error. Please try another image.",
        ) from exc

    duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
    return {
        "success": True,
        "filename": file.filename,
        "processing_ms": duration_ms,
        **result,
    }


if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
