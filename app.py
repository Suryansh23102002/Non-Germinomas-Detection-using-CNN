# Import necessary libraries
from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
import tensorflow as tf
from flask_cors import CORS
import io

# Initialize the Flask application
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing to allow frontend communication

# Load the pre-trained Keras model
try:
    # Adding compile=False can speed up loading and is safe for inference.
    model = tf.keras.models.load_model('brain_tumor_model.h5', compile=False)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Define the class labels
CLASS_LABELS = ['Glioma Tumor', 'Meningioma Tumor', 'No Tumor', 'Pituitary Tumor']

def preprocess_image(image_bytes):
    """
    Preprocesses the uploaded image using TensorFlow to ensure consistency
    with the training environment.
    - Decodes the image from bytes and ensures it has 3 channels (RGB).
    - Resizes the image to 150x150 pixels.
    - Normalizes the pixel values to be between 0 and 1.
    - Adds a batch dimension.
    """
    # Decode the image using TensorFlow. This handles various formats and ensures 3 channels.
    image = tf.io.decode_image(image_bytes, channels=3)
    # Resize the image to the target dimensions (150x150)
    image = tf.image.resize(image, [150, 150])
    # Normalize the pixel values to the [0, 1] range.
    image = image / 255.0
    # Add a batch dimension at the beginning, as the model expects a batch of images.
    image = tf.expand_dims(image, axis=0)
    return image

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint to receive an image and return a tumor prediction.
    """
    if model is None:
        return jsonify({'error': 'Model is not loaded, check server logs.'}), 500

    # Check if a file was sent in the request
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400

    file = request.files['file']

    # Check if the file is empty
    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    if file:
        try:
            # Read image bytes from the uploaded file
            image_bytes = file.read()
            
            # Preprocess the image for the model
            processed_image = preprocess_image(image_bytes)
            
            # Make a prediction using the loaded model
            prediction = model.predict(processed_image)
            
            # Get the index of the class with the highest probability
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            # Get the confidence of the prediction
            confidence = float(np.max(prediction))
            # Get the corresponding class label
            predicted_class_label = CLASS_LABELS[predicted_class_index]
            
            # Return the result as JSON
            return jsonify({
                'prediction': predicted_class_label,
                'confidence': confidence
            })
        except Exception as e:
            print(f"Prediction error: {e}")
            return jsonify({'error': 'Error during prediction. Check image format.'}), 500

    return jsonify({'error': 'An unknown error occurred'}), 500

# Run the Flask app
if __name__ == '__main__':
    # Use 0.0.0.0 to make it accessible on your local network
    app.run(host='0.0.0.0', port=5000)