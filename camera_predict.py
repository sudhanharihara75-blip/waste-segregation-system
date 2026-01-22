import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
import json

# Constants
IMG_SIZE = (224, 224)
MODEL_PATH = 'waste_classifier_mobilenetv2.h5'
CLASS_INDICES_PATH = 'class_indices.json'

def load_class_indices():
    if not os.path.exists(CLASS_INDICES_PATH):
        return None
    with open(CLASS_INDICES_PATH, 'r') as f:
        class_indices = json.load(f)
    return {v: k for k, v in class_indices.items()}

def main():
    # Load class mapping
    index_to_class = load_class_indices()
    if index_to_class is None:
        print("Error: Train model first.")
        return

    # Load the model
    if not os.path.exists(MODEL_PATH):
        print("Error: Model not found.")
        return
        
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Initialize Webcam
    cap = cv2.VideoCapture(0)
    
    print("Starting Webcam... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess frame for prediction
        # Resize and convert to RGB
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)
        img = img.astype(np.float32)
        img = preprocess_input(img)
        img = np.expand_dims(img, axis=0)

        # Predict
        predictions = model.predict(img, verbose=0)[0]
        class_idx = np.argmax(predictions)
        predicted_class = index_to_class.get(class_idx, "Unknown")
        confidence = predictions[class_idx] * 100

        # Display result on frame
        label = f"{predicted_class}: {confidence:.2f}%"
        color = (0, 255, 0) # Green
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        cv2.imshow('Waste Segregation System', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
