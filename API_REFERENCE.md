# API Reference

## Base URL

```text
http://127.0.0.1:8000
```

## Endpoints

### `GET /api`

Returns a small service index.

Example response:

```json
{
  "name": "AI Structural Crack Detection API",
  "version": "2.0.0",
  "docs": "/docs",
  "frontend": "/app/",
  "health": "/health",
  "predict": "/predict"
}
```

### `GET /health`

Returns backend readiness information.

Example response:

```json
{
  "status": "ok",
  "service": "AI Structural Crack Detection API",
  "model_backend": "resunet",
  "model_status": "demo-trained",
  "model_ready": true,
  "message": "Segmentation pipeline ready for crack analysis and overlay generation.",
  "model_artifact": "model/resunet.h5"
}
```

### `POST /predict`

Runs crack segmentation on a single uploaded image.

Request:

- `file`: required image upload
- `sensitivity`: optional form field
  - `auto`
  - `precise`
  - `balanced`
  - `faint`

Example `curl` request:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -F "file=@sample.jpg" ^
  -F "sensitivity=auto"
```

Successful response fields:

- `success`
- `filename`
- `processing_ms`
- `original_image`
- `predicted_mask`
- `overlay_image`
- `confidence`
- `crack_ratio`
- `mask_pixels`
- `inference_mode`
- `requested_sensitivity`
- `sensitivity`
- `model_backend`
- `model_status`
- `model_ready`
- `message`

Example response:

```json
{
  "success": true,
  "filename": "sample.jpg",
  "processing_ms": 183.52,
  "original_image": "data:image/png;base64,...",
  "predicted_mask": "data:image/png;base64,...",
  "overlay_image": "data:image/png;base64,...",
  "confidence": 0.91,
  "crack_ratio": 0.021,
  "mask_pixels": 1378,
  "inference_mode": "heuristic-calibrated",
  "requested_sensitivity": "auto",
  "sensitivity": "balanced",
  "model_backend": "resunet",
  "model_status": "demo-trained",
  "model_ready": true,
  "message": "Segmentation completed using automatic mode with balanced sensitivity."
}
```

## Supported Upload Formats

- JPG
- JPEG
- PNG
- WEBP
- AVIF

Maximum upload size: `15 MB`

## Interactive Docs

Open:

```text
http://127.0.0.1:8000/docs
```
