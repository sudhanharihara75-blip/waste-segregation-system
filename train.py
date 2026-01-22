import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import os
import json
import numpy as np
from sklearn.utils import class_weight

# --- Configuration for Green AI ---
# Smaller image size reduces computation
IMG_SIZE = (224, 224) 
BATCH_SIZE = 8 
EPOCHS = 100 
LEARNING_RATE = 2e-5 
DATASET_DIR = 'dataset'
CLASS_INDICES_PATH = 'class_indices.json'

def build_model(num_classes):
    """
    Builds a lightweight model using MobileNetV2.
    Green AI Principle: Transfer Learning with Fine-Tuning.
    """
    # Load MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    
    # Fine-Tuning: Unfreeze the last block of layers
    base_model.trainable = True
    
    # Freezing all layers except the last 30
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Add custom layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x) # Efficient downsampling
    x = Dropout(0.5)(x) # High dropout for regularization on small data
    output = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    return model

def main():
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Dataset directory '{DATASET_DIR}' not found.")
        return

    # Data Augmentation - Enhanced for Paper vs Plastic
    # Adding brightness/channel shifts helps distinguish shiny plastic from matte paper
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2, 
        zoom_range=0.3,
        brightness_range=[0.8, 1.2], # Important for material detection
        channel_shift_range=20.0,    # Helps with color variations
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2 
    )

    print("Loading data...")
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    if train_generator.samples == 0:
        print("No images found!")
        return

    # --- Class Index Validation & Saving ---
    class_indices = train_generator.class_indices
    print(f"Class Mappings: {class_indices}")
    num_classes = len(class_indices)

    with open(CLASS_INDICES_PATH, 'w') as f:
        json.dump(class_indices, f)
    print(f"Class mappings saved to {CLASS_INDICES_PATH}")

    # --- Class Weight Calculation ---
    # Green AI Principle: Algorithmic Efficiency
    # Instead of collecting more data (energy intensive), we use math to balance the loss.
    # This prevents the model from ignoring the minority class (Paper).
    class_weights_list = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    class_weights = dict(enumerate(class_weights_list))
    print(f"Computed Class Weights: {class_weights}")

    # Build Model
    model = build_model(num_classes)
    
    # Compile Model
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()

    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        restore_best_weights=True,
        verbose=1
    )

    # Train with Class Weights
    print("Starting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=max(1, train_generator.samples // BATCH_SIZE),
        validation_data=validation_generator,
        validation_steps=max(1, validation_generator.samples // BATCH_SIZE),
        epochs=EPOCHS,
        callbacks=[early_stopping],
        class_weight=class_weights # Apply the fix here
    )

    # Save the model
    model.save('waste_classifier_mobilenetv2.h5')
    print("Model saved as 'waste_classifier_mobilenetv2.h5'")

if __name__ == "__main__":
    main()
