# 🧠 Tumor Detection System

> **Team**: Team-12 [ISE] | **Guide**: Dr. Krushita Shetty  
> **Stack**: FastAPI · MobileNetV2 · Grad-CAM · React 19 · Vite · TailwindCSS v4

A brain tumor detection system that analyzes MRI scans using a fine-tuned deep learning model and returns:
- **Diagnosis** (Tumor / No Tumor)
- **Grad-CAM Heatmap** — neural network attention visualization
- **Contour Outline** — traditional image processing overlay
- **Confidence %**, **Affected Area %**, execution logs

---

## 📁 Directory Structure

```
tumor_detection/
├── Main.html               ← Landing page
├── HTML/
│   ├── dataset.html        ← Sample MRI dataset gallery
│   └── papers.html         ← Research papers viewer
│
├── backend/                ← FastAPI inference server (PRIMARY)
│   ├── main.py             ← API routes + prediction logic
│   ├── model.py            ← MobileNetV2 architecture
│   ├── train.py            ← Training pipeline
│   ├── saved_model.pth     ← Trained model weights
│   └── requirements.txt
│
├── frontend/               ← React + Vite UI
│   ├── src/
│   │   ├── App.jsx         ← Main component
│   │   └── index.css       ← Neumorphic design system
│   ├── package.json
│   └── vite.config.js
│
├── dataset/                ← Training images (tumor/ & no_tumor/ subfolders)
├── brain_tumor_dataset/    ← Alternative dataset layout
└── model/                  ← Legacy SVM model files
```

---

## 🚀 Quick Start

### 1. Backend (FastAPI)

```bash
cd backend
pip install -r requirements.txt
python main.py
# Server runs at http://localhost:5000
# API docs at http://localhost:5000/docs
```

**Environment variables (optional):**
| Variable | Default | Description |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins (e.g. `http://localhost:5173`) |
| `GRADCAM_THRESHOLD` | `0.25` | Noise threshold for Grad-CAM heatmap (0.0–1.0) |

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
# UI runs at http://localhost:5173
```

### 3. Landing Page

Open `Main.html` directly in a browser — no server required.

---

## 🏋️ Training the Model

Ensure your dataset is organized as:

```
dataset/
├── tumor/
│   ├── img001.jpg
│   └── ...
└── no_tumor/
    ├── img001.jpg
    └── ...
```

Then run:

```bash
cd backend
python train.py
```

Trained model is saved to `backend/saved_model.pth`.

> **Tip:** For best results, use at least **500+ images per class**. 
> A good public dataset: [Kaggle — Brain MRI Images](https://www.kaggle.com/navoneel/brain-mri-images-for-brain-tumor-detection)

---

## 🔌 API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Welcome message |
| `GET` | `/health` | Model status + device info |
| `GET` | `/docs` | Interactive Swagger UI |
| `POST` | `/predict` | Upload MRI image → returns diagnosis + images |

**POST /predict — Response:**
```json
{
  "diagnosis": "Tumor Detected",
  "tumor_stage": "Malignant",
  "tumor_percentage": "23.45%",
  "confidence": "88.12%",
  "original_image": "<base64>",
  "heatmap_image": "<base64>",
  "contour_image": "<base64>",
  "logs": ["File: scan.jpg (120.4 KB)", "Inference time: 312.5 ms", "..."]
}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch + MobileNetV2 (transfer learning) |
| Explainability | Grad-CAM (`pytorch-grad-cam`) |
| API | FastAPI + Uvicorn |
| Frontend | React 19 + Vite + TailwindCSS v4 |
| Animations | Framer Motion |
| Icons | Lucide React |
| Classical ML (legacy) | scikit-learn SVM + HOG features |

---

## ⚠️ Known Limitations

1. **Small training dataset** — currently ~12-24 local samples. Accuracy improves significantly with larger datasets (500+ per class).
2. **Binary classification only** — detects tumor vs. no tumor. Multi-class (Glioma/Meningioma/Pituitary) not yet implemented.
3. **No authentication** — suitable for local/demo use only. Add JWT auth before any clinical deployment.
