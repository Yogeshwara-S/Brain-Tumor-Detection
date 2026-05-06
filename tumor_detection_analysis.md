# 🧠 Tumor Detection Project — Full Analysis & Improvement Report

> **Project Location:** `C:\Users\Bhargava V N\Desktop\tumor_detection`  
> **Team:** Team-12 [ISE] | **Guide:** Dr. Krushita Shetty  
> **Report Generated:** 2026-03-25

---

## 📁 Project Structure Overview

```
tumor_detection/
├── Main.html                    ← Landing/Home page (static HTML)
├── app.py                       ← Legacy Flask backend (SVM-based)
├── train_and_save_model.py      ← SVM model training script
├── server.js                    ← Node.js middleware launcher
├── requirements.txt             ← Root-level Python deps (legacy)
│
├── backend/                     ← Modern FastAPI backend
│   ├── main.py                  ← FastAPI app w/ Grad-CAM + Contour
│   ├── model.py                 ← MobileNetV2 model definition
│   ├── train.py                 ← Deep learning training pipeline
│   ├── saved_model.pth          ← Trained PyTorch model (8.7 MB)
│   └── requirements.txt         ← Backend Python deps
│
├── frontend/                    ← React + Vite UI
│   ├── src/
│   │   ├── App.jsx              ← Main UI component
│   │   ├── index.css            ← Neumorphic design system
│   │   └── App.css              ← Additional styles (Vite default)
│   ├── package.json             ← Node deps (React, Axios, Framer Motion)
│   └── vite.config.js           ← Vite + TailwindCSS v4 config
│
├── templates/index.html         ← Legacy Flask template (old UI)
├── HTML/
│   ├── dataset.html             ← Dataset gallery viewer
│   └── papers.html              ← Research papers PDF viewer
│
├── model/                       ← SVM/classical ML models
│   ├── svm_model.joblib         ← HOG + SVM (11 MB)
│   ├── scaler_model.joblib      ← Feature scaler (0.8 MB)
│   ├── cnn_svm_model.pkl        ← Pixel SVM pipeline
│   └── tumor_detection_svm_cnn_model.pkl
│
├── brain_tumor_dataset/         ← DL training data (no_tumor/, tumor/)
├── dataset/                     ← SVM training data (positive/, negative/)
├── images/                      ← Sample test images
├── real_world_data/             ← Extended dataset splits
├── data/                        ← Organized train/test data
└── static/                      ← Flask static assets (confusion_matrix.png)
```

---

## 🔬 What the Project Does

This is a **Brain Tumor Detection System** that analyzes MRI scan images using machine learning to determine whether a brain tumor is present, along with visual explanations of the prediction.

---

## ⚙️ How It Works — Component by Component

### 1. 🌐 Landing Page (`Main.html`)
- **What:** A static HTML welcome page for the system.
- **How:** Uses a green-themed navbar with dropdown menus. Links to:
  - A dataset gallery (`HTML/dataset.html`)
  - Research papers viewer (`HTML/papers.html`)
  - The main detection app (`http://localhost:3000/`)
- **Note:** All `href` paths use hardcoded absolute Windows paths (`C:\Users\Admin\Desktop\...`) from the original developer's machine, making them **broken on any other machine**.

---

### 2. 📄 Dataset & Papers Pages (`HTML/`)

| File | Purpose |
|---|---|
| `dataset.html` | Shows a grid of sample tumor-positive and tumor-negative MRI images side by side |
| `papers.html` | Lists 10 research papers (PDFs) with an inline iframe viewer |

- **Note:** Both pages use absolute paths pointing to `C:\Users\Admin\Desktop\...` — completely non-portable.

---

### 3. 🖥️ Node.js Launch Server (`server.js`)
- **What:** An Express.js mini-server that acts as a **launcher** for the Python backend.
- **How:** 
  - Serves `app.html` (a simple control panel) at `http://localhost:3000`
  - Exposes two POST endpoints:
    - `/train-model` → runs `python train_and_save_model.py`
    - `/run-app` → runs `python app.py`
  - Acts as a bridge between the browser and Python processes via `child_process.exec`

---

### 4. 🧪 Legacy Flask Backend (`app.py`)

**Technology:** Flask + OpenCV + scikit-learn (HOG + SVM)

**How it works:**
1. Accepts a POST request with an uploaded image at `/upload`
2. Reads the image with OpenCV and converts to grayscale (128×128)
3. Extracts **HOG (Histogram of Oriented Gradients)** features from the resized image
4. Normalizes features using a pre-trained `StandardScaler`
5. Feeds into a trained **SVM classifier** (`svm_model.joblib`) → predicts 0 (no tumor) or 1 (tumor)
6. If tumor detected:
   - Applies Gaussian blur → Binary threshold → creates green mask overlay
   - Finds contours → draws green outlines on tumor region
   - Calculates **tumor area percentage** from contour areas
7. Returns: diagnosis, tumor stage, percentage, cancer chance, original + processed image (base64), and debug logs

**Model path bug:** Hardcoded to `C:/Users/Bhargava V N/Desktop/-/tumor_detection/model` — notice the errant `-` folder in path.

---

### 5. 🤖 SVM Model Training (`train_and_save_model.py`)

**Technology:** scikit-learn SVM + OpenCV

**How it works:**
1. Loads images from `brain_tumor_dataset/` (folders: `no_tumor/`, `tumor/`)
2. Reads each image in **grayscale**, resizes to 64×64, **flattens to 4096-dimensional pixel vector**
3. Splits into 80/20 train/test
4. Trains a **pipeline**: `StandardScaler` → `SVC(kernel='linear', probability=True)`
5. Saves model to `model/cnn_svm_model.pkl`

---

### 6. 🧠 Modern Deep Learning Backend (`backend/`)

**Technology:** FastAPI + PyTorch + MobileNetV2 + Grad-CAM

#### `model.py` — Model Architecture
- Uses **MobileNetV2** (ImageNet pretrained) via TorchVision
- Replaces the final classifier head with a 2-class linear layer (no_tumor, tumor)
- Compact, mobile-friendly architecture (~3.4M parameters)

#### `train.py` — Training Pipeline
1. Loads dataset from `dataset/` using `ImageFolder` (expects `no_tumor/`, `tumor/` subfolders)
2. Data augmentation: resize 224×224, random horizontal flip, ±10° rotation, ImageNet normalization
3. 80/20 train/validation split
4. **Fine-tunes only** the last convolutional block (`model.features[-1]`) — keeps earlier layers frozen for transfer learning
5. Optimizer: `Adam(lr=0.0005)`, Loss: `CrossEntropyLoss`
6. Saves the best model by validation accuracy to `saved_model.pth`
7. Default: **25 epochs, batch size 8**

#### `main.py` — FastAPI Inference Server
The core inference pipeline has **3 parallel outputs** per prediction:

| Step | What it does |
|---|---|
| **1. Prediction** | Forward pass through MobileNetV2, softmax → confidence score + class |
| **2. Grad-CAM** | Generates heatmap from `model.features[-1]` showing which regions triggered the prediction. Low-confidence activations (<0.25) are zeroed out to reduce noise. |
| **3. Contour Outline** | Legacy green-highlight method via Gaussian blur + binary threshold + OpenCV contours (for comparison) |

**Returns** (all as base64 PNGs):
- `original_image` — raw upload
- `heatmap_image` — Grad-CAM overlay (neural attention)
- `contour_image` — Green contour overlay (traditional method)
- Plus: `diagnosis`, `tumor_stage`, `tumor_percentage`, `cancer_chance`, `logs`

---

### 7. ⚛️ React Frontend (`frontend/`)

**Technology:** React 19 + Vite + TailwindCSS v4 + Framer Motion + Axios + Lucide icons

**UI Flow:**
1. **Upload Screen** — drag-and-drop or click to browse (accepts JPEG/PNG/JPG)
2. **Loading Screen** — animated spinning brain icon with pulse effects
3. **Results Screen** — shows:
   - Color-coded diagnosis banner (red for tumor, green for no tumor)
   - Confidence %, affected area %
   - Side-by-side comparison: Original | Contour Outline | Grad-CAM Heatmap
   - Execution logs panel

**Design:** Neumorphic light theme (soft shadows, raised/pressed effects), Framer Motion animations for page transitions.

**API Call:** `POST http://localhost:5000/predict` (FastAPI backend)

---

## 🏗️ Architecture: Two Parallel Systems

```mermaid
graph TD
    LandingPage["Main.html (Landing)"]
    LandingPage -->|"Get Started"| FE["React Frontend (localhost:3000)"]
    LandingPage -->|"Dataset"| DS["HTML/dataset.html"]
    LandingPage -->|"Papers"| PA["HTML/papers.html"]

    FE -->|"POST /predict"| BE["FastAPI Backend (localhost:5000)"]
    BE -->|"MobileNetV2"| PRED["Prediction"]
    BE -->|"Grad-CAM"| HEAT["Heatmap"]
    BE -->|"Contours"| CONT["Contour Image"]

    OldFE["templates/index.html (Legacy)"] -->|"POST /upload"| FLASK["Flask (app.py, localhost:5000)"]
    FLASK -->|"HOG + SVM"| SVM_PRED["SVM Prediction"]
```

> **The project has evolved through two generations:**
> - **Gen 1 (Legacy):** Flask + SVM + HOG features + Contour detection → `app.py` + `templates/index.html`
> - **Gen 2 (Current):** FastAPI + MobileNetV2 + Grad-CAM → `backend/main.py` + `frontend/`

---

## 🚨 Bugs & Critical Issues

### 🔴 HIGH PRIORITY

| # | Issue | Location | Detail |
|---|---|---|---|
| 1 | **Hardcoded absolute paths** | `Main.html`, `HTML/dataset.html`, `HTML/papers.html` | All `href`/`src` point to `C:\Users\Admin\Desktop\...` — broken on any machine |
| 2 | **Legacy model path has typo (`-` folder)** | `app.py` line 26 | Path is `C:/Users/.../Desktop/-/tumor_detection/model` — the `-` causes FileNotFoundError |
| 3 | **Two conflicting backends on same port** | `app.py` & `backend/main.py` | Both try to run on port 5000. If both run, one will crash |
| 4 | **`App.css` is Vite boilerplate** | `frontend/src/App.css` | Contains Vite default styles for the hero section — has nothing to do with the actual app |
| 5 | **`cancer_chance` label is misleading** | `backend/main.py` line 82 | Returns model confidence as "cancer chance" — semantically wrong; confidence ≠ cancer probability |
| 6 | **Tumor stage is binary only** | `app.py` line 71, `backend/main.py` line 81 | Labels everything as either "Malignant" or "Benign" with no real staging logic |

### 🟡 MEDIUM PRIORITY

| # | Issue | Location | Detail |
|---|---|---|---|
| 7 | **No input validation on file type (backend)** | `backend/main.py` | Any file can be uploaded; no MIME-type check server-side |
| 8 | **CORS is fully open** | `backend/main.py` line 24 | `allow_origins=["*"]` — acceptable for dev, dangerous in production |
| 9 | **Small training dataset** | `brain_tumor_dataset/`, `dataset/` | Only ~12-24 images visible in the sample folders — insufficient for robust accuracy |
| 10 | **No model versioning or retraining UI** | Entire project | No way for a user to retrain or update the model via the UI |
| 11 | **`server.js` is an insecure launcher** | `server.js` | Runs Python scripts via `exec()` — no sanitization, no error boundaries |
| 12 | **Inconsistent dataset folder structure** | Multiple folders | `brain_tumor_dataset/`, `data/`, `dataset/`, `images/`, `real_world_data/` — fragmented with no clear convention |

---

## 🛠️ What Can Be Improved

### ✅ 1. Fix Hardcoded Paths (Critical)
Replace all absolute `C:\Users\Admin\...` paths with **relative paths** or environment variables. This affects `Main.html`, `dataset.html`, `papers.html`.

```html
<!-- Before (broken) -->
<img src="C:\Users\Admin\Desktop\Tumour detection\tumor_detection\HTML\img.jpg">
<!-- After -->
<img src="./img.jpg">
```

---

### ✅ 2. Consolidate Into a Single Backend
Remove the legacy `app.py` (Flask) and make the FastAPI backend the single source of truth. The `server.js` launcher is unnecessary complexity once the FastAPI server is properly configured.

---

### ✅ 3. Improve Model Accuracy

| Technique | Benefit |
|---|---|
| Use a larger dataset (e.g., Brain MRI from Kaggle — 3,000+ images) | Better generalization |
| Add more augmentations (brightness, contrast, elastic deformations) | More robust to real-world variation |
| Unfreeze more layers during fine-tuning (deeper feature learning) | More tumor-specific feature extraction |
| Try EfficientNetB0 or ResNet50 as alternatives | Potentially higher accuracy |
| Use k-fold cross-validation instead of a single split | More reliable accuracy estimate |

---

### ✅ 4. Improve Grad-CAM Heatmap Quality
The current threshold of `0.25` for noise reduction is hardcoded. Improvements:
- Make the threshold configurable per use case
- Use **Guided Grad-CAM** or **ScoreCAM** for sharper localization
- Apply **morphological operations** (erosion/dilation) to clean up the heatmap mask
- Add a **side-by-side opacity slider** in the UI to blend original with heatmap

---

### ✅ 5. Add Tumor Type Classification
Currently only detects tumor vs. no tumor. Extend to classify:
- **Glioma** vs **Meningioma** vs **Pituitary Tumor** vs **No Tumor**
- This requires a different dataset (e.g., Br35H or Kaggle Brain Tumor MRI Dataset)

---

### ✅ 6. Improve the Frontend UX

| Improvement | Detail |
|---|---|
| Add confidence gauge/bar | Visual confidence meter instead of just text |
| Image zoom on click | Allow enlarging the result images |
| Report download (PDF) | Let user download a report with images + diagnosis |
| Dark mode toggle | The neumorphic theme currently only supports light mode |
| Image annotation tools | Let clinicians mark regions manually for comparison |
| Upload history | Keep a local history of past scans |

---

### ✅ 7. Production Readiness

| Issue | Fix |
|---|---|
| CORS open to all | Restrict to known frontend origin |
| No authentication | Add JWT-based auth for clinical use |
| No HTTPS | Add SSL/TLS certificates |
| No rate limiting | Protect `/predict` from abuse |
| No logging to file | Add persistent logging (e.g., to a log file or database) |
| No health check endpoint | Add `GET /health` to confirm model is loaded |

---

### ✅ 8. Code Organization Cleanup

| Change | Benefit |
|---|---|
| Delete `App.css` boilerplate | Remove dead Vite default code |
| Unify dataset directories | Merge `brain_tumor_dataset/`, `dataset/`, `data/`, `real_world_data/` under one `datasets/` folder |
| Add a `README.md` at project root | Document setup steps, architecture, how to run |
| Add `.env` file for paths/ports | Avoid all hardcoded values |
| Add `Dockerfile` | Make it one-command deployable |

---

### ✅ 9. Metrics & Monitoring

The project currently shows no performance metrics to the end user or developer:
- Add a **confusion matrix endpoint** (`/metrics`) that shows accuracy, precision, recall, F1
- Display **inference time** in the UI logs
- Track a **confidence calibration curve** over time

---

### ✅ 10. Testing

There are zero automated tests in this project currently:
- Add **unit tests** for feature extraction, image preprocessing
- Add **integration tests** that POST a known image and verify the response
- Add **CI/CD pipeline** (GitHub Actions) to run tests on push

---

## 📊 Technology Summary

| Layer | Technology | Status |
|---|---|---|
| Deep Learning Model | MobileNetV2 (PyTorch) | ✅ Active |
| Explainability | Grad-CAM via `pytorch-grad-cam` | ✅ Active |
| API Server | FastAPI + Uvicorn | ✅ Active |
| Frontend | React 19 + Vite + TailwindCSS v4 | ✅ Active |
| Legacy ML | HOG + SVM (scikit-learn) | ⚠️ Keep for reference only |
| Legacy Server | Flask | ⚠️ Deprecated, should be removed |
| Launcher | Node.js + Express | ⚠️ Unnecessary, can be removed |
| Dataset | Brain MRI images (~12-24 local, needs expansion) | ❌ Too small |
| Testing | None | ❌ Missing |
| Documentation | Minimal (`README.md` in frontend only) | ❌ Missing |

---

## 🔑 Key Takeaways

1. **The project has two generations of code** coexisting — the modern FastAPI+React stack is the one to focus on.
2. **The biggest technical risk** is the small dataset — model accuracy depends entirely on data quality and quantity.
3. **The biggest operational risk** is all the hardcoded paths — the project can't run on any machine other than the original developer's.
4. **The Grad-CAM implementation is solid** but has known noise issues that can be improved with thresholding tuning.
5. **The UI is well-designed** (neumorphic, animated, clean) but lacks features like PDF export, zoom, and dark mode.
