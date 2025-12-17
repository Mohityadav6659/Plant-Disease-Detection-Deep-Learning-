# Plant Disease Detection - Streamlit App (Keras 3 Compatible)

This repository contains a CNN-based plant disease classifier deployed as a Streamlit web app, trained on the PlantVillage dataset.

---

## 🌱 Dataset

This model is trained on the PlantVillage dataset available on Kaggle:  
https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset

---

## 📦 Package Contents

### Files Included

- `PlantDiseaseModel.keras` - Trained model (Keras 3 native format) **PREFERRED**
- `PlantDiseaseModel.h5` - Trained model (H5 legacy format)
- `PlantDiseaseModel.weights.h5` - Model weights only
- `model_architecture.json` - Model architecture
- `streamlit_app.py` - Streamlit application
- `class_names.json` - List of 38 disease classes
- `requirements.txt` - Python dependencies
- Training visualization images (PNG files), if included (e.g. confusion matrix, sample predictions, training history)

### Files Not Included in the Repo

To keep the GitHub repository lightweight and within size limits, the following are **not** uploaded:

- Local virtual environment folders (e.g. `myenv`, `venv`, `.venv`)
- Very large trained model variants or intermediate checkpoints (if any exceed GitHub’s size limits)
- Large raw training logs, intermediate artifacts, or additional heavy result files

These can be regenerated locally using the notebook and the Kaggle dataset, or stored externally (Kaggle, Google Drive, etc.) rather than in the repository. [web:12][web:34]

---

## 🚀 Quick Start Guide

### Step 1: Clone and extract

1. Clone the repository or download the ZIP from GitHub.
2. Extract the ZIP file (if downloaded).

### Step 2: Install dependencies

Create and activate a virtual environment (recommended), then install requirements:

pip install -r requirements.txt

### Step 3: Run the application

### Step 4: Access the app

Open your browser and navigate to:  
`http://localhost:8501`

---

## 📱 How to Use

1. Upload a plant leaf image (JPG, JPEG, PNG).
2. Click **"Predict Disease"**.
3. View the predicted disease class and confidence score.

---

## Streamlit App Screenshots

![Home Screen](streamlit_home.png)
![Prediction Example](streamlit_prediction.png)

📊 Model Information
Architecture: CNN (3 Conv layers + Dense layers)

Input: 224×224 RGB images

Output: 38 plant disease classes

Framework: TensorFlow / Keras 3

Dataset: PlantVillage (Kaggle link above)

🔧 Model Loading Priority
The app tries to load models in this order:

PlantDiseaseModel.keras (Keras 3 native - best compatibility)

PlantDiseaseModel.h5 (legacy H5 with recompilation)

Weights + Architecture (PlantDiseaseModel.weights.h5 + model_architecture.json)

❗ Troubleshooting
Model loading error?
Ensure at least one model file is present in the project directory.

Check TensorFlow/Keras version compatibility (Keras 3 is recommended).

Prefer the .keras format for best compatibility and safety.

Keras 3 vs Keras 2?
This app is designed for Keras 3 (TensorFlow 2.15+). [web:36]

For older setups, use the legacy H5 loading path with appropriate TensorFlow/Keras versions.

Port already in use?
If 8501 is already in use, either stop the existing process or run Streamlit on a different port:

text
streamlit run streamlit_app.py --server.port 8502
⚙️ System Requirements
Python: 3.9 or higher

TensorFlow: 2.15.0 or higher (Keras 3)

RAM: Minimum 4 GB (8 GB recommended)
