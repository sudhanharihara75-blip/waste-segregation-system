import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import sys
import os
import json

# Suppress TensorFlow logs to keep output clean
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

# Constants
IMG_SIZE = (224, 224)
MODEL_PATH = 'waste_classifier_mobilenetv2.h5'
CLASS_INDICES_PATH = 'class_indices.json'

def load_class_indices():
    """
    Loads class indices from the JSON file generated during training.
    """
    if not os.path.exists(CLASS_INDICES_PATH):
        return None
    
    with open(CLASS_INDICES_PATH, 'r') as f:
        class_indices = json.load(f)
    
    # Invert the dictionary: {class_name: index} -> {index: class_name}
    index_to_class = {v: k for k, v in class_indices.items()}
    return index_to_class

def preprocess_image(image_path):
    """
    Loads and preprocesses an image for MobileNetV2.
    """
    if not os.path.exists(image_path):
        return None

    # Load image using OpenCV
    img = cv2.imread(image_path)
    if img is None:
        return None

    # Convert BGR to RGB (OpenCV uses BGR, Keras uses RGB)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to match model input
    img = cv2.resize(img, IMG_SIZE)
    
    # Convert manually to float array before preprocessing
    img = img.astype(np.float32)

    # Use MobileNetV2 preprocessing (scales to -1 to 1)
    img = preprocess_input(img)
    
    # Add batch dimension (1, 224, 224, 3)
    img = np.expand_dims(img, axis=0)
    
    return img

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        return

    image_path = sys.argv[1]
    
    # Load class mapping
    index_to_class = load_class_indices()
    if index_to_class is None:
        print("Error: Train model first.")
        return

    # Load the model
    if not os.path.exists(MODEL_PATH):
        print("Error: Model not found.")
        return
        
    try:
        # valid input for compile argument in older/newer keras versions? Default is True. 
        # compile=False prevents matching optimizer state which is unnecessary for prediction
        model = tf.keras.models.load_model(MODEL_PATH, compile=False) 
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Preprocess
    processed_img = preprocess_image(image_path)
    if processed_img is None:
        print("Error: Could not process image.")
        return

    # Predict
    # verbose=0 suppresses the progress bar
    predictions = model.predict(processed_img, verbose=0)[0] 
    
    class_idx = np.argmax(predictions)
    predicted_class = index_to_class.get(class_idx, "Unknown")
    confidence = predictions[class_idx] * 100

    # Output the prediction
    print("-" * 30)
    print(f"PREDICTION: {predicted_class.upper()}")
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("-" * 30)
    print(f"the wastage is {predicted_class}")

if __name__ == "__main__":
    main()
