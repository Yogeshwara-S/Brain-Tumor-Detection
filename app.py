"""
⚠️  LEGACY BACKEND — DO NOT USE FOR NEW WORK
This Flask + SVM backend is kept for historical reference only.
The active backend is: backend/main.py  (FastAPI + MobileNetV2 + Grad-CAM)
Run that instead:  cd backend && python main.py
"""
from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import joblib
import base64
import os
import logging

app = Flask(__name__)

# Set up logging
log_messages = []

class ListHandler(logging.Handler):
    def emit(self, record):
        log_messages.append(self.format(record))

handler = ListHandler()
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(message)s')
handler.setFormatter(formatter)
logging.getLogger().addHandler(handler)
logging.getLogger().setLevel(logging.DEBUG)

# Model paths — use relative paths so this works on any machine
model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
svm_model_path = os.path.join(model_dir, 'svm_model.joblib')
scaler_model_path = os.path.join(model_dir, 'scaler_model.joblib')

# Load the trained models and scaler
svm = joblib.load(svm_model_path)
scaler = joblib.load(scaler_model_path)

def extract_features(image):
    hog = cv2.HOGDescriptor()
    features = hog.compute(image).flatten()
    logging.debug(f'Extracted features: {features}')
    return features

def detect_tumor(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized_image = cv2.resize(gray_image, (128, 128))
    features = extract_features(resized_image).reshape(1, -1)
    scaled_features = scaler.transform(features)
    logging.debug(f'Scaled features: {scaled_features}')
    prediction = svm.predict(scaled_features)
    logging.debug(f'Prediction: {prediction}')

    if prediction[0] == 1:
        blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
        _, thresh = cv2.threshold(blurred_image, 150, 255, cv2.THRESH_BINARY)
        mask = np.zeros_like(image)
        mask[:, :, 1] = thresh
        highlighted_image = cv2.addWeighted(image, 0.7, mask, 0.3, 0)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(highlighted_image, contours, -1, (0, 255, 0), 2)

        # Calculate tumor-affected area percentage
        tumor_area = sum(cv2.contourArea(c) for c in contours)
        total_area = gray_image.shape[0] * gray_image.shape[1]
        tumor_percentage = (tumor_area / total_area) * 100
        logging.debug(f'Tumor percentage: {tumor_percentage:.2f}%')

        return prediction[0], highlighted_image, tumor_percentage
    else:
        return prediction[0], image, 0.0


def stage(prediction):
    return 'Malignant' if prediction == 1 else 'Benign'

@app.route('/')
def home():
    return render_template('index.html')
@app.route('/upload', methods=['POST'])
def upload():
    log_messages.clear()
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'})

    image_file = request.files['image']
    if image_file.filename == '':
        return jsonify({'error': 'No image selected'})

    try:
        image = cv2.imdecode(np.frombuffer(image_file.read(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({'error': 'Invalid image file'})

        result, processed_image, tumor_percentage = detect_tumor(image)
        result_text = 'Tumor Detected' if result == 1 else 'No Tumor'
        tumor_stage = stage(result)
        cancer_chance = f"{min(max(tumor_percentage, 10), 95):.2f}%" if result == 1 else "0%"

        _, original_img_encoded = cv2.imencode('.png', image)
        original_img_base64 = base64.b64encode(original_img_encoded).decode('utf-8')

        _, processed_img_encoded = cv2.imencode('.png', processed_image)
        processed_img_base64 = base64.b64encode(processed_img_encoded).decode('utf-8')

        return jsonify({
            'diagnosis': result_text,
            'tumor_stage': tumor_stage,
            'tumor_percentage': f"{tumor_percentage:.2f}%",
            'cancer_chance': cancer_chance,
            'original_image': original_img_base64,
            'image': processed_img_base64,
            'logs': log_messages
        })

    except Exception as e:
        logging.error(f'Error processing image: {e}')
        return jsonify({'error': str(e), 'logs': log_messages})


if __name__ == '__main__':
    # NOTE: Use port 5001 to avoid conflict with FastAPI backend on 5000
    app.run(debug=True, port=5001)
