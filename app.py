from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import cv2

app = Flask(__name__)

model = load_model("fake_currrecy_detection.h5")

def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (224,224))
    img = img/255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/')
def home():
    return render_template("view.html")

@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']
    path = "temp.jpg"
    file.save(path)

    img = preprocess_image(path)

    pred = model.predict(img)

    if pred[0][0] > 0.5:
        result = "Original Currency"
    else:
        result = "Fake Currency"

    return render_template("view.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)