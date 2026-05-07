# AI Structural Crack Detection

This project detects structural cracks from infrastructure images and marks the crack regions at pixel level using a ResU-Net-based deep learning model.

## What This Project Does

The application takes a surface image from a wall, slab, bridge, or other infrastructure element and produces:

- the original image
- a predicted crack mask
- a highlighted overlay image
- confidence, crack area, mask pixels, sensitivity, and latency metrics

The active implementation is a **FastAPI + TensorFlow + OpenCV** web application with a polished glassmorphism frontend served from the same backend.

## Why ResU-Net Is Used

ResU-Net is the modified U-Net variant used in this project because residual connections improve gradient flow and help preserve thin crack structures that standard segmentation pipelines often miss.

## Current Repository Note

The active application is the FastAPI web app inside:

- `backend/`
- `frontend/`
- `model/`

Some root-level PyTorch and Streamlit files remain from an earlier experimental rewrite. They are not part of the running web application.

## Active Folder Structure

```text
MAJOR PROJECT FINAL/
|-- backend/
|   |-- main.py
|   |-- model_loader.py
|   `-- predict.py
|-- frontend/
|   |-- index.html
|   |-- script.js
|   `-- style.css
|-- model/
|   |-- resunet.h5
|   |-- resunet.meta.json
|   `-- resunet_builder.py
|-- dataset/
|   |-- Positive/
|   `-- Negative/
|-- utils/
|   |-- helpers.py
|   `-- __init__.py
|-- requirements.txt
|-- README.md
|-- START_HERE.md
|-- SETUP.md
`-- API_REFERENCE.md
```

## How The Active App Works

1. The frontend lets you upload an image and choose a sensitivity preset.
2. The backend preprocesses the image and runs ResU-Net inference when usable weights are available.
3. A calibrated crack-extraction pipeline builds the binary mask.
4. The app returns the original image, crack mask, overlay, and summary metrics.

## Windows Setup In VS Code

Open the project folder in VS Code and run:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run The Project

Start the backend:

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

Open the web application:

- `http://127.0.0.1:8000/app/`
- `http://127.0.0.1:8000/docs`

## API Endpoints

- `GET /health`
- `POST /predict`
- `GET /docs`

## `/predict` Output

The prediction endpoint returns:

- original image
- predicted crack mask
- overlay image
- confidence
- crack ratio
- mask pixels
- processing time
- inference mode
- requested and applied sensitivity

## Supported Upload Formats

- JPG
- JPEG
- PNG
- WEBP
- AVIF

Maximum upload size: `15 MB`

## Expected Output In The UI

After upload and prediction, the dashboard shows:

- original image card
- predicted mask card
- overlay card
- comparison slider
- download buttons
- metric cards for confidence, crack area, mask pixels, sensitivity, latency, and mode

## Known Model Limitation

The included `model/resunet.h5` artifact is a **demo-trained** weight file. The app is fully runnable, but segmentation quality still depends heavily on the calibrated crack-extraction logic. For production-quality accuracy, replace the demo weights with a properly trained ResU-Net checkpoint built on labeled crack masks.

## Useful Commands

Create environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run backend:

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

Check health:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

## Additional Docs

- [START_HERE.md](./START_HERE.md)
- [SETUP.md](./SETUP.md)
- [API_REFERENCE.md](./API_REFERENCE.md)
