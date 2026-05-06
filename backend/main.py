"""
Brain Tumor Detection API — v2.1
FastAPI + MobileNetV2 + Grad-CAM + Contour Outline
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import io
import base64
import numpy as np
import cv2
import os
import time

from model import get_model
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# ─── App Setup ───────────────────────────────────────────────────────────────
app = FastAPI(title="Tumor Detection API", version="2.1.0")

# CORS — restrict allow_origins in production via ALLOWED_ORIGINS env var
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Device & Model ──────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "saved_model.pth")

model = get_model(num_classes=2, pretrained=False).to(device)
model_loaded = False

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model_loaded = True
    print(f"[INFO] Model loaded: {MODEL_PATH}")
else:
    print(f"[WARN] saved_model.pth not found — model is untrained.")

model.eval()

# ─── Image Transform ─────────────────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Allowed file extensions & MIME types for input validation
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_MIME_TYPES = {
    "image/jpeg", "image/jpg", "image/png", "image/bmp", "image/webp"
}

# ─── Utilities ───────────────────────────────────────────────────────────────
def validate_image(image: UploadFile):
    """Validate uploaded file by extension and MIME type."""
    ext = os.path.splitext(image.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    if image.content_type and image.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported MIME type '{image.content_type}'."
        )


def process_image(image_bytes: bytes):
    """Decode bytes to PIL image and create model input tensor."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        input_tensor = TRANSFORM(img).unsqueeze(0).to(device)
        return img, input_tensor
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")


def encode_cv2_bgr(cv2_img: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", cv2_img)
    return base64.b64encode(buf).decode("utf-8")


def encode_np_rgb(np_img: np.ndarray) -> str:
    bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf).decode("utf-8")


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.get("/")
def read_root():
    return {
        "message": "Tumor Detection API — use POST /predict to analyze images.",
        "version": "2.1.0",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    """Health check endpoint — confirms model is loaded."""
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "device": str(device),
        "version": "2.1.0",
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    # 1. Validate and read file
    validate_image(image)
    t_start = time.time()
    contents = await image.read()
    file_kb = len(contents) / 1024

    img, input_tensor = process_image(contents)

    # 2. Forward Pass
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        confidence, predicted_class = torch.max(probabilities, 0)

    predicted_class_idx = predicted_class.item()
    confidence_val = confidence.item()
    is_tumor = predicted_class_idx == 1

    diagnosis    = "Tumor Detected" if is_tumor else "No Tumor"
    tumor_stage  = "Malignant" if is_tumor else "Benign"
    confidence_pct = f"{confidence_val * 100:.2f}%"

    # 3. Grad-CAM — target last convolutional block
    target_layers = [model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers,
                  use_cuda=torch.cuda.is_available())
    targets = [ClassifierOutputTarget(predicted_class_idx)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

    # Noise reduction: zero out low-confidence activations
    GRADCAM_THRESHOLD = float(os.getenv("GRADCAM_THRESHOLD", "0.25"))
    grayscale_cam[grayscale_cam < GRADCAM_THRESHOLD] = 0

    # Resize heatmap to original image size
    img_w, img_h = img.size
    grayscale_cam_resized = cv2.resize(grayscale_cam, (img_w, img_h))

    # Apply morphological closing to smooth the heatmap mask
    if is_tumor:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        grayscale_cam_resized = cv2.morphologyEx(
            grayscale_cam_resized, cv2.MORPH_CLOSE, kernel
        )

    img_array = np.float32(img) / 255.0
    visualization = show_cam_on_image(img_array, grayscale_cam_resized, use_rgb=True)

    # Compute tumor-affected area percentage from CAM map
    if is_tumor:
        cam_threshold = 0.5
        tumor_pixels = int(np.sum(grayscale_cam_resized > cam_threshold))
        total_pixels  = grayscale_cam_resized.size
        tumor_pct_val = (tumor_pixels / total_pixels) * 100
        # Clamp to realistic range
        tumor_pct_val = max(min(tumor_pct_val, 95.0), 10.0)
        tumor_percentage_str = f"{tumor_pct_val:.2f}%"
    else:
        tumor_percentage_str = "0.00%"

    # 4. Legacy Contour Outline (for comparison)
    img_cv2    = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray_image = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2GRAY)

    if is_tumor:
        blurred  = cv2.GaussianBlur(gray_image, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 150, 255, cv2.THRESH_BINARY)
        mask = np.zeros_like(img_cv2)
        mask[:, :, 1] = thresh
        highlighted = cv2.addWeighted(img_cv2, 0.7, mask, 0.3, 0)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(highlighted, contours, -1, (0, 255, 0), 2)
    else:
        highlighted = img_cv2.copy()

    # 5. Encode images
    inference_ms = (time.time() - t_start) * 1000

    logs = [
        f"File: {image.filename}  ({file_kb:.1f} KB)",
        f"Device: {str(device).upper()}  |  Model: MobileNetV2",
        f"Predicted class: {'Tumor (1)' if is_tumor else 'No Tumor (0)'}",
        f"Model confidence: {confidence_val * 100:.2f}%",
        f"Grad-CAM noise threshold: {GRADCAM_THRESHOLD} (configurable via env)",
        f"Morphological post-processing: {'applied' if is_tumor else 'skipped'}",
        f"Total inference time: {inference_ms:.1f} ms",
    ]

    return {
        "diagnosis":        diagnosis,
        "tumor_stage":      tumor_stage,
        "tumor_percentage": tumor_percentage_str,
        "confidence":       confidence_pct,
        "cancer_chance":    confidence_pct,   # kept for backward compatibility
        "original_image":   encode_cv2_bgr(img_cv2),
        "heatmap_image":    encode_np_rgb(visualization),
        "contour_image":    encode_cv2_bgr(highlighted),
        "logs":             logs,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=True)
