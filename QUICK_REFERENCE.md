# 📋 Quick Reference Card

## 🚀 Launch Commands

### Windows
```bash
# Terminal 1: Backend
python -m uvicorn backend.main:app --reload

# Terminal 2: Frontend
cd frontend
python -m http.server 8001
```

### Linux/Mac
```bash
# Terminal 1: Backend
python3 -m uvicorn backend.main:app --reload

# Terminal 2: Frontend
cd frontend
python3 -m http.server 8001
```

---

## 📂 File Locations

| Component | File | Purpose |
|-----------|------|---------|
| **Backend** | `backend/main.py` | FastAPI app |
| **Model Loader** | `backend/model_loader.py` | Load ResU-Net |
| **Predictor** | `backend/predict.py` | Image prediction |
| **Frontend** | `frontend/index.html` | HTML page |
| **Styling** | `frontend/style.css` | UI design |
| **Logic** | `frontend/script.js` | JavaScript |
| **Model Builder** | `model/resunet_builder.py` | Build model |
| **Model File** | `model/resunet.h5` | Pre-trained weights |

---

## 🌐 URLs

| Service | URL |
|---------|-----|
| Backend | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| API Docs (ReDoc) | http://localhost:8000/redoc |
| Frontend (direct) | file://frontend/index.html |
| Frontend (server) | http://localhost:8001 |

---

## 🔧 Installation

```bash
# 1. Virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Dependencies
pip install -r requirements.txt

# 3. Build model
python model/resunet_builder.py

# 4. Start backend
python -m uvicorn backend.main:app --reload
```

---

## 📡 API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/` | API info |
| GET | `/health` | Health check |
| POST | `/predict` | Single prediction |
| POST | `/predict-batch` | Batch predictions |

---

## 🎨 Dark/Light Mode

- **Toggle Button**: Top-right navbar
- **Storage**: LocalStorage (persists across sessions)
- **Theme Colors**: CSS variables in `:root`
- **Classes**: `html.dark-mode` toggles theme

---

## 📊 Key Features

✅ ResU-Net semantic segmentation  
✅ FastAPI backend  
✅ Glassmorphism UI  
✅ Dark/light mode toggle  
✅ Image comparison slider  
✅ Download predictions  
✅ Batch processing  
✅ Responsive design  
✅ CORS enabled  
✅ Base64 output encoding  

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| Model not found | `python model/resunet_builder.py` |
| Connection refused | Ensure backend is running |
| CORS error | Already enabled in code |
| Out of memory | Close other apps, restart |
| Module not found | `pip install -r requirements.txt` |

---

## 🎯 Prediction Workflow

```
1. Upload Image
   └─> Validate file (JPEG/PNG/BMP/WebP, <10MB)
   
2. Preprocess
   └─> Resize to 256x256
   └─> Normalize to 0-1
   
3. Predict
   └─> ResU-Net inference
   └─> Get binary mask (0-1)
   
4. Post-process
   └─> Threshold mask at 0.5
   └─> Create overlay (red highlights)
   └─> Encode to base64
   
5. Response
   └─> Original image
   └─> Crack mask
   └─> Overlay visualization
   └─> Confidence score
```

---

## 🎨 Dark Mode CSS

```css
/* Light Mode (Default) */
--bg-primary: #f5f7fa;
--text-primary: #1a1a2e;
--accent: #6366f1;

/* Dark Mode */
.dark-mode {
  --bg-primary: #0f172a;
  --text-primary: #f1f5f9;
  --accent: #818cf8;
}
```

---

## 📱 Responsive Breakpoints

| Device | Width | Layout |
|--------|-------|--------|
| Mobile | <768px | Single column |
| Tablet | 768-1199px | 2 columns |
| Desktop | 1200px+ | Multi-column |

---

## 🔐 File Upload Validation

- **Max Size**: 10MB
- **Formats**: JPEG, PNG, BMP, WebP
- **Min Size**: 256x256 (auto-resized)
- **Color**: RGB or Grayscale

---

## 📝 Configuration Files

| File | Purpose |
|------|---------|
| `.env.example` | Environment variables template |
| `config.py` | Centralized configuration |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container image |
| `docker-compose.yml` | Container orchestration |

---

## 🚢 Docker Quick Start

```bash
# Build and run
docker-compose up --build

# Access
# Frontend: http://localhost
# Backend: http://localhost:8000

# Stop
docker-compose down
```

---

## 🧪 Testing

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -F "file=@image.jpg"

# Batch prediction
curl -X POST http://localhost:8000/predict-batch \
  -F "files=@img1.jpg" \
  -F "files=@img2.jpg"
```

---

## 📚 Important Paths

```python
# Backend
API_URL = 'http://localhost:8000'
MODEL_PATH = 'model/resunet.h5'
INPUT_SIZE = 256
THRESHOLD = 0.5

# Frontend
API_BASE_URL = 'http://localhost:8000'
```

---

## 🔍 Model Details

- **Architecture**: ResU-Net (U-Net with residual blocks)
- **Input**: 256×256×3 RGB
- **Output**: 256×256×1 binary mask
- **Loss**: Binary crossentropy
- **Optimizer**: Adam (lr=0.001)
- **Size**: ~150MB

---

## 🎯 UI Components

| Component | File | Feature |
|-----------|------|---------|
| Navbar | HTML | Logo + theme toggle |
| Upload Card | CSS | Drag & drop area |
| Results Grid | CSS | Image display |
| Slider | JS | Before/after comparison |
| Buttons | CSS | Download + new analysis |
| Loader | CSS | Animated spinner |
| Error Box | HTML | Error messages |

---

## 💾 Output Files

When you download predictions:

1. **original_image.png** - Original input
2. **crack_mask.png** - Binary mask (B&W)
3. **overlay_visualization.png** - Red overlays on cracks

---

## 🌟 Key JavaScript Functions

```javascript
// Upload handling
handleFileSelect(file)

// API call
predictCracks()

// Display results
displayResults(result)

// Dark mode
toggleDarkMode()

// Comparison slider
updateComparisonSlider()

// Download
downloadImage(base64Data, filename)
```

---

## 📊 Performance Targets

| Metric | Target |
|--------|--------|
| Health check | <10ms |
| First prediction | 3-5s |
| Subsequent predictions | 1-2s |
| Batch (3 images) | 4-6s |
| Model load time | 2-3s |

---

## 🎓 Learning Resources

- **U-Net**: https://arxiv.org/abs/1505.04597
- **FastAPI**: https://fastapi.tiangolo.com
- **Keras**: https://keras.io
- **Glassmorphism**: https://css-tricks.com/backdrop-filter/

---

## ✅ Deployment Checklist

- [ ] Model built and tested
- [ ] Backend API running
- [ ] Frontend accessible
- [ ] All endpoints tested
- [ ] Dark mode working
- [ ] Images downloading
- [ ] Responsive on mobile
- [ ] Error handling verified

---

**Print this card and keep it handy!** 📌
