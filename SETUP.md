# Setup Guide

## Active Application

The project currently runs as a **FastAPI web application** with:

- backend API in `backend/`
- glassmorphism frontend in `frontend/`
- TensorFlow ResU-Net artifact in `model/resunet.h5`

## Windows Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run The Backend

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

## Open The App

- UI: `http://127.0.0.1:8000/app/`
- Docs: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

## Supported Uploads

- `.jpg`
- `.jpeg`
- `.png`
- `.webp`
- `.avif`

Maximum size: `15 MB`

## Dataset Layout Used In This Repository

```text
dataset/
├── Positive/
└── Negative/
```

## Important Note About Accuracy

The web app is runnable out of the box, but the included model artifact is marked `demo-trained`. The current app combines that artifact with a calibrated crack-extraction pipeline. If you need production-grade accuracy, replace the model artifact with properly trained ResU-Net weights.

## Health Check Command

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

## Common Problems

### Dependencies not installed

```powershell
pip install -r requirements.txt
```

### Backend not running

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

### Browser says prediction failed

- verify the file is a supported image format
- verify the file is smaller than `15 MB`
- check the backend terminal for any server-side exception
