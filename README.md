# Traffic Sign Recognition using CNN

A deep learning project for classifying traffic signs into 43 different classes using a Convolutional Neural Network (CNN) trained on the GTSRB (German Traffic Sign Recognition Benchmark) dataset.

## 📌 Project Overview

Traffic Sign Recognition is an important computer vision problem for applications such as Advanced Driver Assistance Systems (ADAS) and autonomous vehicles.

The objective of this project is to build a CNN-based image classification model that can recognize and classify traffic signs from images.

The model takes a traffic sign image as input and predicts which of the 43 traffic sign classes it belongs to.

## 🎯 Objectives

- Build a CNN-based traffic sign classification system.
- Perform image preprocessing and normalization.
- Train a multi-class CNN classifier.
- Evaluate the model on an unseen test dataset.
- Analyze model performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- Save the trained model for future inference.

## 📊 Dataset

This project uses the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset.

The dataset is loaded using the Hugging Face `datasets` library.

**Dataset source:**  
https://huggingface.co/datasets/bazyl/GTSRB

### Dataset Characteristics

- **Number of classes:** 43
- **Image format:** RGB
- **Input image size:** 30 × 30 × 3
- **Training data:** Used for model training and validation
- **Test data:** Kept completely separate and used only for final evaluation
- **Test samples:** 12,630
- **Training samples:** 39,209

## 🧠 Methodology

The project follows the following pipeline:

```text
GTSRB Dataset
      ↓
Load Dataset
      ↓
Image Preprocessing
      ↓
Resize Images to 30 × 30
      ↓
RGB Conversion
      ↓
Pixel Normalization
      ↓
Train / Validation Split
      ↓
CNN Model
      ↓
Training
      ↓
Validation
      ↓
Final Evaluation on Unseen Test Set
      ↓
Classification Report + Confusion Matrix
      ↓
Save Trained Model
```

## 🏗️ CNN Architecture

```text
Input (30×30×3)
      ↓
Conv2D (32 filters, 5x5) → ReLU
      ↓
Conv2D (32 filters, 5x5) → ReLU
      ↓
MaxPooling2D
      ↓
Dropout (0.25)
      ↓
Conv2D (64 filters, 3x3) → ReLU
      ↓
Conv2D (64 filters, 3x3) → ReLU
      ↓
MaxPooling2D
      ↓
Dropout (0.25)
      ↓
Flatten
      ↓
Dense (256) → ReLU
      ↓
Dropout (0.5)
      ↓
Dense (43) → Softmax
```

**Total Parameters:** 242,251

**Compilation:**
- Optimizer: Adam
- Loss Function: Categorical Cross-Entropy
- Epochs: 15
- Batch Size: 64

## 📈 Results

| Metric | Score |
|---|---|
| **Final Test Accuracy** | **96.94%** |
| Weighted F1-Score | 0.97 |
| Macro F1-Score | 0.95 |
| Training Accuracy | ~98.5% |

The model shows strong generalization, with training and validation curves closely tracking each other, indicating minimal overfitting. The confusion matrix shows a strong diagonal pattern, confirming correct classification across most of the 43 classes, with minor confusion occurring between visually similar signs (e.g., different speed limit signs).

## 🧠 Why These Design Choices?

| Choice | Reason |
|---|---|
| CNN over ANN | Preserves spatial information via convolution filters; ANN flattens images and loses spatial relationships |
| Softmax output | Converts logits into probabilities summing to 1 for multi-class classification |
| ReLU activation | Speeds up training and reduces vanishing gradient problem |
| Max Pooling | Reduces feature map size, computation, and overfitting risk |
| Dropout | Randomly deactivates neurons during training to reduce overfitting |
| Adam Optimizer | Combines momentum with adaptive learning rates for faster convergence |
| Categorical Cross-Entropy | Standard loss function for multi-class classification problems |

## 🚧 Challenges Faced

- **Similar-looking signs** (e.g., Speed Limit 30 vs 50) — addressed through CNN's ability to learn subtle visual differences
- **Class imbalance** — some classes had significantly fewer training samples, affecting per-class performance
- **Data format inconsistency** — handled cases where image data was returned as raw bytes vs PIL Image objects during preprocessing
- **Avoiding data leakage** — restructured the pipeline to use a proper train/validation/test split instead of validating on the test set directly

##  Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Image Processing:** OpenCV, PIL
- **Data Handling:** NumPy, Pandas, Hugging Face Datasets
- **Evaluation:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn

##  Real-World Applications

- Advanced Driver Assistance Systems (ADAS)
- Self-driving cars
- Smart dash cameras
- Autonomous robots
- Intelligent traffic monitoring systems

##  Future Improvements

- [ ] Data augmentation (rotation, zoom, brightness, shift) for improved robustness
- [ ] Transfer learning using pretrained models (ResNet, MobileNet, EfficientNet)
- [ ] Real-time detection using YOLO + CNN classifier pipeline
- [ ] Model deployment via Streamlit for live web-based predictions
- [ ] TensorFlow Lite conversion for mobile/edge deployment

##  Repository Structure
