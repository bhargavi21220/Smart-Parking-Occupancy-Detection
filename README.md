# 🅿️ Smart Parking Occupancy Detection Using CNN

## 📌 Project Overview

Smart Parking Occupancy Detection is a Deep Learning-based application that identifies whether a parking space is **FREE** or **OCCUPIED** using parking lot images.

This project uses a Convolutional Neural Network (CNN) to classify parking images and a Streamlit web application to provide real-time predictions through an interactive interface.

## 🎯 Objectives

- Detect parking space availability using image classification.
- Build a CNN model for parking occupancy prediction.
- Preprocess and normalize parking images.
- Develop an interactive web application using Streamlit.
- Display prediction results and probability scores.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Convolutional Neural Networks (CNN)
- NumPy
- OpenCV
- Pillow (PIL)
- Streamlit
- Matplotlib
- Seaborn
- Scikit-learn

## 📂 Dataset

**Dataset:** CNRPark+EXT

The dataset contains parking space images categorized into:

- FREE – Available parking spaces.
- BUSY – Occupied parking spaces.

Dataset source:

https://github.com/fabiocarrara/deep-parking

## ⚙️ Data Preprocessing

The following preprocessing steps were performed:

1. Loaded parking images from the dataset.
2. Resized images to 64 × 64 pixels.
3. Converted images into RGB format.
4. Normalized pixel values between 0 and 1.
5. Assigned binary labels:
   - 0 – FREE
   - 1 – OCCUPIED
6. Split the dataset into training and testing sets.

## 🧠 CNN Model Architecture

The CNN model consists of:

1. Convolutional Layer – 32 filters.
2. Max Pooling Layer.
3. Convolutional Layer – 64 filters.
4. Max Pooling Layer.
5. Flatten Layer.
6. Fully Connected Dense Layer – 64 neurons.
7. Dropout Layer – 0.5.
8. Output Layer – Sigmoid activation.

Model Configuration:

Optimizer: Adam

Loss Function: Binary Crossentropy

Evaluation Metric: Accuracy

Epochs: 5

Batch Size: 32

📊 Model Performance

The trained CNN model achieved:

Metric

Result

Test Accuracy

96.19%

Test Loss

0.1009

The model was evaluated using a separate test dataset.

🌐 Streamlit Web Application

The application provides:

Parking image upload.

Image preview.

FREE / OCCUPIED classification.

Prediction probability visualization.

Interactive dashboard.

🚀 How to Run the Project Locally

1. Clone the repository

git clone https://github.com/YOUR_USERNAME/Smart-Parking-Occupancy-Detection.git

2. Navigate to the project folder

cd Smart-Parking-Occupancy-Detection

3. Create a virtual environment

python -m venv .venv

4. Activate the environment

Windows:

.venv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

6. Run the Streamlit application

python -m streamlit run app.py

The application will open in your browser.

📁 Project Structure

Smart-Parking-Occupancy-Detection/
│
├── app.py
├── parking_cnn_model.keras
├── requirements.txt
├── README.md
└── .gitignore

Technologies: Python | TensorFlow | CNN | Streamlit | Computer Vision
