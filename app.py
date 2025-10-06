from flask import Flask, render_template, request
from keras.models import load_model
import numpy as np
import cv2
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load model and labels
model = load_model("keras_model.h5", compile=False)
class_names = open("labels.txt", "r").readlines()

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html', prediction=None, image_path=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', prediction="No file uploaded", image_path=None)

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', prediction="No selected file", image_path=None)

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Read and preprocess image
        image = cv2.imread(filepath)
        image = cv2.resize(image, (224, 224))  # Match model input
        image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
        image = (image / 127.5) - 1  # Normalize between -1 and 1

        # Prediction
        prediction = model.predict(image)
        index = np.argmax(prediction)
        class_name = class_names[index].strip()
        confidence = prediction[0][index]

        result_text = f"Predicted Class: {class_name} ({confidence * 100:.2f}%)"

        return render_template(
            'index.html',
            prediction=result_text,
            image_path=filepath
        )

if __name__ == '__main__':
    app.run(debug=True)

