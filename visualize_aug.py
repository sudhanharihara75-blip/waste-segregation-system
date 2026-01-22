import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import matplotlib.pyplot as plt
import os
import numpy as np

# Green AI Config
IMG_SIZE = (224, 224)
DATASET_DIR = 'dataset'

def visualize_augmentation():
    # Define the same augmentation as training
    datagen = ImageDataGenerator(
        rescale=1./255, # We use simple rescale for visualization to make it viewable
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Get a sample image from 'organic' class
    img_dir = os.path.join(DATASET_DIR, 'organic')
    files = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    
    if not files:
        print("No images found in organic folder")
        return

    img_path = os.path.join(img_dir, files[0])
    print(f"Visualizing augmentation for: {img_path}")
    
    img = load_img(img_path, target_size=IMG_SIZE)
    x = img_to_array(img)
    x = x.reshape((1,) + x.shape)

    # Generate augmented images
    i = 0
    plt.figure(figsize=(12, 6))
    for batch in datagen.flow(x, batch_size=1):
        ax = plt.subplot(2, 4, i + 1)
        plt.imshow(batch[0])
        plt.axis('off')
        plt.title(f"Augmented {i+1}")
        
        i += 1
        if i >= 8: # Show 8 examples
            break
            
    plt.tight_layout()
    plt.savefig('augmentation_preview.png')
    print("Saved preview to 'augmentation_preview.png'")

if __name__ == "__main__":
    visualize_augmentation()
