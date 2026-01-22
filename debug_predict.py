import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import sys
import os
import json

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

IMG_SIZE = (224, 224)
MODEL_PATH = 'waste_classifier_mobilenetv2.h5'
CLASS_INDICES_PATH = 'class_indices.json'

def load_class_indices():
    if not os.path.exists(CLASS_INDICES_PATH):
        return None
    with open(CLASS_INDICES_PATH, 'r') as f:
        class_indices = json.load(f)
    index_to_class = {v: k for k, v in class_indices.items()}
    return index_to_class

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

def debug_prediction(image_path):
    index_to_class = load_class_indices()
    if not os.path.exists(MODEL_PATH):
        print("Model not found.")
        return

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    processed_img = preprocess_image(image_path)
    
    predictions = model.predict(processed_img, verbose=0)[0]
    
    print("\n--- DEBUG INFO ---")
    print(f"Image: {image_path}")
    print("Confidences:")
    for i, conf in enumerate(predictions):
        class_name = index_to_class.get(i, "Unknown")
        print(f"  {class_name}: {conf:.4f}")
    
    class_idx = np.argmax(predictions)
    predicted_class = index_to_class.get(class_idx, "Unknown")
    print(f"\nFinal Result: the wastage is {predicted_class}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        debug_prediction(sys.argv[1])
    else:
        print("Provide image path.")
