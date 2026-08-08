# Traffic Sign Recognition using CNN

A deep learning project for classifying traffic signs into 43 different classes using a Convolutional Neural Network (CNN) trained on the GTSRB (German Traffic Sign Recognition Benchmark) dataset.

## 📌 Project Overview

Traffic Sign Recognition is an important computer vision problem in applications such as Advanced Driver Assistance Systems (ADAS) and autonomous vehicles.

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
- **Image channels:** RGB (3 channels)
- **Input image size:** 30 × 30 pixels
- **Training data:** Used for model training and validation
- **Test data:** Kept completely separate and used only for final evaluation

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
