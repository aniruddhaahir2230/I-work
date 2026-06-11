import os
import uuid
import base64
import numpy as np
from io import BytesIO
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from PIL import Image
from pymongo import MongoClient
from utils.preprocess import preprocess_image

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

try:
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000)
    client.server_info()
    db = client["fruit_ai_db"]
    predictions_col = db["predictions"]
    print("MongoDB connected successfully.")
except Exception as e:
    print(f"MongoDB not available: {e}")
    predictions_col = None

model = None
CLASS_LABELS = ['Apple', 'Banana', 'Grape', 'Mango', 'Strawberry']
MODEL_PATH = os.path.join('model', 'fruit_model.h5')

if os.path.exists(MODEL_PATH):
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Could not load model: {e}")
else:
    print("Model file not found. Run train_model.py first.")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def save_to_db(filename, predicted_class, confidence):
    if predictions_col is None:
        return
    record = {
        "filename": filename,
        "predicted_class": predicted_class,
        "confidence": round(float(confidence), 4),
        "timestamp": datetime.utcnow()
    }
    try:
        predictions_col.insert_one(record)
    except Exception as e:
        print(f"DB write error: {e}")


def run_prediction(img):
    if model is None:
        return "Model not loaded", 0.0
    img_array = preprocess_image(img)
    preds = model.predict(img_array, verbose=0)
    idx = int(np.argmax(preds[0]))
    confidence = float(preds[0][idx]) * 100
    return CLASS_LABELS[idx], confidence


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    img = None
    filename = None

    if 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        img = Image.open(filepath).convert('RGB')

    elif request.json and 'image' in request.json:
        data_url = request.json['image']
        header, encoded = data_url.split(',', 1)
        image_bytes = base64.b64decode(encoded)
        img = Image.open(BytesIO(image_bytes)).convert('RGB')
        filename = f"{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(filepath)

    else:
        return jsonify({'error': 'No image provided'}), 400

    predicted_class, confidence = run_prediction(img)
    save_to_db(filename, predicted_class, confidence)

    return jsonify({
        'predicted_class': predicted_class,
        'confidence': round(confidence, 2),
        'filename': filename,
        'timestamp': datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')
    })


@app.route('/history')
def history():
    records = []
    if predictions_col is not None:
        try:
            raw = list(predictions_col.find().sort('timestamp', -1).limit(50))
            for r in raw:
                r['_id'] = str(r['_id'])
                r['timestamp'] = r['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
                records.append(r)
        except Exception as e:
            print(f"DB read error: {e}")
    return render_template('history.html', records=records)


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)