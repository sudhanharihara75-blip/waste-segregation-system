import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

DATASET_DIR = 'dataset'

def variance_of_laplacian(image):
    """
    Compute the Laplacian of the image and then return the focus
    measure, which is simply the variance of the Laplacian.
    High likelyhood of blur if variance is low.
    """
    return cv2.Laplacian(image, cv2.CV_64F).var()

def check_images():
    print(f"Checking images in {DATASET_DIR}...\n")
    
    total_images = 0
    corrupt_images = 0
    blurry_images = 0
    small_images = 0
    
    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = os.path.join(root, file)
                total_images += 1
                
                try:
                    # Read image
                    img = cv2.imread(file_path)
                    
                    if img is None:
                        print(f"[ERROR] Could not read: {file_path}")
                        corrupt_images += 1
                        continue
                        
                    h, w, c = img.shape
                    
                    # Check size
                    if h < 100 or w < 100:
                        print(f"[WARNING] Very small image: {file_path} ({w}x{h})")
                        small_images += 1
                        
                    # Check for blur (simple heuristric)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    fm = variance_of_laplacian(gray)
                    
                    # Threshold for blurriness often around 100, but data dependent
                    # We'll just flag very low ones
                    if fm < 50: 
                        print(f"[WARNING] Potential blurry image: {file_path} (Score: {fm:.2f})")
                        blurry_images += 1
                        
                except Exception as e:
                    print(f"[ERROR] Exception checking {file_path}: {e}")
                    corrupt_images += 1

    print("\n--- Summary ---")
    print(f"Total Images: {total_images}")
    print(f"Corrupt/Unreadable: {corrupt_images}")
    print(f"Very Small (<100px): {small_images}")
    print(f"Potentially Blurry: {blurry_images}")

if __name__ == "__main__":
    check_images()
