# Eco-Friendly Waste Classifier

This project implements a lightweight image classification model using **Green AI principles** to classify waste into: `plastic`, `paper`, `metal`, `organic`.

## Green AI Principles Used
1.  **Efficient Architecture**: We use **MobileNetV2**, a model designed specifically for mobile and edge devices. It uses depthwise separable convolutions to drastically reduce the number of parameters and computations (FLOPs) compared to standard CNNs.
2.  **Transfer Learning**: Instead of training from scratch (which consumes huge amounts of energy), we reuse a model pre-trained on ImageNet. We only fine-tune the final classification layer.
3.  **Early Stopping**: The training script monitors validation loss and stops training automatically when the model stops improving, preventing wasted electricity on unnecessary epochs.
4.  **Input Resizing**: Processing smaller images (224x224) reduces the memory and compute power needed for every single inference.

## Setup
1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Data**:
    - Put your images into the `dataset/` folder structure created for you.
    - `dataset/plastic/`
    - `dataset/paper/`
    - `dataset/metal/`
    - `dataset/organic/`
    - *Note: You need at least a few images in each folder for the code to run.*

## Usage

### Training
To train the model:
```bash
python train.py
```
This will save the model as `waste_classifier_mobilenetv2.h5`.

### Prediction (Static Image)
To classify a new image:
```bash
python predict.py path/to/your/image.jpg
```

### Real-time Identification (Webcam)
To use your webcam for real-time waste identification:
```bash
python camera_predict.py
```
*Press 'q' to quit the camera window.*

## detailed Steps Explanation

### Step 1: Data Loading & Augmentation
We use `ImageDataGenerator` to load images on the fly (saving RAM) and augment them (rotating, flipping). This allows us to train a robust model even with a smaller dataset, further saving energy on data collection storage and processing.

### Step 2: The Model (MobileNetV2)
We load MobileNetV2 with `weights='imagenet'` but `include_top=False`. This gives us a powerful feature extractor without the heavy final layers. We freeze these weights (`base_model.trainable = False`) so backpropagation only needs to update our new, small dense layer.

### Step 3: Training
We use `Adam` optimizer and `categorical_crossentropy` loss. The `EarlyStopping` callback is our safety net against energy waste.

### Step 4: Inference
We use OpenCV to load and resize the image to 224x224, normalize it (divide by 255), and pass it through the trained model.
