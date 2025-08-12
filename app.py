import numpy as np
import os
from keras.models import load_model
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from tensorflow.keras.utils import load_img, img_to_array

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = load_model("skin.h5")

# Ensure upload folder exists
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Define class labels
index = [
    'Actinic Keratosis - Must undergo Cryotherapy.',
    'Dermatofibroma - It is Harmless, but needs to be removed surgically.',
    'Melanoma - It is a serious form of skin cancer, must be treated immediately.',
    'Seborrheic Keratosis - It is a type of skin growth which is harmless.',
    'Squamous Cell Carcinoma - It is a common type of skin cancer and can be treated by Laser Surgery.'
]

@app.route('/')
def index_page():
    return render_template('UIndex.html')

@app.route('/predict', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return "No image part in the request"

    f = request.files['image']
    if f.filename == '':
        return "No selected image"

    # Secure the filename and save the uploaded image
    filename = secure_filename(f.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    f.save(filepath)

    # Preprocess the image
    try:
        img = load_img(filepath, target_size=(64, 64))  # Load and resize image
        x = img_to_array(img)  # Convert image to array
        x = np.expand_dims(x, axis=0)  # Expand dimensions for model input

        # Make predictions
        preds = model.predict(x)
        preds_class = np.argmax(preds, axis=1)[0]  # Get predicted class

        # Return prediction result
        result = "The predicted disease is: " + index[preds_class]
        return result

    except Exception as e:
        return f"Error processing image: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
