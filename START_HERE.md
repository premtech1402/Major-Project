# Start Here

Use this file if you want the shortest path to running the active FastAPI web application.

## 1. Install Dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Start The App

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

## 3. Open The Web UI

- `http://127.0.0.1:8000/app/`
- `http://127.0.0.1:8000/docs`

## 4. Use The Workspace

1. Upload a crack or surface image.
2. Leave sensitivity on `Auto` for the first pass.
3. Click `Analyze image`.
4. Review the original image, mask, overlay, and metrics.

## Troubleshooting

If the backend is not reachable:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

If the request fails, start the backend again with the `uvicorn` command above.
