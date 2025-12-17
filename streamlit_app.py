"""
Plant Disease Detection System - Keras 3 Compatible
Streamlit web application for detecting plant diseases using deep learning.
"""

import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
import json
import os
import sys

# ============================================
# CONFIGURATION
# ============================================

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# STYLING
# ============================================

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================
# TITLE
# ============================================

st.markdown('<h1 class="main-header">🌿 Plant Disease Detection System</h1>', unsafe_allow_html=True)
st.markdown("---")
st.write("Upload an image of a plant leaf to detect diseases using deep learning.")

# ============================================
# MODEL LOADING - KERAS 3 COMPATIBLE
# ============================================

@st.cache_resource(show_spinner=False)
def load_model():
    """Load model with Keras 3 compatibility - tries multiple formats"""
    
    with st.spinner("Loading model..."):
        try:
            # Option 1: Try .keras format (Keras 3 native)
            if os.path.exists('PlantDiseaseModel.keras'):
                model = keras.models.load_model('PlantDiseaseModel.keras')
                st.sidebar.success("✅ .keras format loaded")
                return model
            
            # Option 2: Try H5 with compile=False
            elif os.path.exists('PlantDiseaseModel.h5'):
                model = keras.models.load_model('PlantDiseaseModel.h5', compile=False)
                
                # Recompile for Keras 3
                model.compile(
                    optimizer=keras.optimizers.Adam(learning_rate=0.001),
                    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    metrics=['accuracy']
                )
                
                st.sidebar.success("✅ H5 format loaded & recompiled")
                return model
            
            # Option 3: Load from weights + architecture
            elif os.path.exists('PlantDiseaseModel.weights.h5') and os.path.exists('model_architecture.json'):
                
                # Load architecture
                with open('model_architecture.json', 'r') as json_file:
                    model_json = json_file.read()
                
                # Create model from JSON
                model = keras.models.model_from_json(model_json)
                
                # Load weights
                model.load_weights('PlantDiseaseModel.weights.h5')
                
                # Compile
                model.compile(
                    optimizer=keras.optimizers.Adam(learning_rate=0.001),
                    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    metrics=['accuracy']
                )
                
                st.sidebar.success("✅ Weights + architecture loaded")
                return model
            
            else:
                st.error("❌ No compatible model file found!")
                st.info("Required: PlantDiseaseModel.keras, PlantDiseaseModel.h5, or weights+architecture")
                return None
                
        except Exception as e:
            st.error(f"❌ Model loading error: {str(e)}")
            
            # Show detailed error info
            with st.expander("🔍 Error Details"):
                st.code(str(e))
                st.write("**Troubleshooting:**")
                st.write("1. Ensure model files are in the correct directory")
                st.write("2. Check TensorFlow/Keras version compatibility")
                st.write(f"3. Current versions - TensorFlow: {tf.__version__}, Keras: {keras.__version__}")
            
            return None

@st.cache_data(show_spinner=False)
def load_class_names():
    """Load class names from JSON"""
    
    try:
        with open('class_names.json', 'r') as f:
            class_names = json.load(f)
        
        if not class_names or len(class_names) == 0:
            st.error("❌ class_names.json is empty")
            return None
        
        return class_names
        
    except FileNotFoundError:
        st.error("❌ class_names.json not found")
        return None
        
    except json.JSONDecodeError:
        st.error("❌ Invalid JSON format in class_names.json")
        return None
        
    except Exception as e:
        st.error(f"❌ Error loading class names: {str(e)}")
        return None

# ============================================
# PREDICTION FUNCTION
# ============================================

def predict_disease(model, image, class_names):
    """Predict disease with Keras 3 compatibility"""
    
    try:
        # Preprocess image
        img = image.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)
        
        # Handle different image modes
        if len(img_array.shape) == 2:
            # Grayscale -> RGB
            img_array = np.stack([img_array] * 3, axis=-1)
        elif img_array.shape[-1] == 4:
            # RGBA -> RGB
            img_array = img_array[..., :3]
        elif img_array.shape[-1] != 3:
            st.error(f"❌ Unsupported image format: {img_array.shape}")
            return None, 0, None
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, 0)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)
        
        # Apply softmax and convert to numpy
        predictions_prob = tf.nn.softmax(predictions[0]).numpy()
        
        # Get prediction
        predicted_idx = int(np.argmax(predictions_prob))
        
        if predicted_idx >= len(class_names):
            st.error(f"❌ Invalid prediction index: {predicted_idx}")
            return None, 0, None
        
        predicted_class = class_names[predicted_idx]
        confidence = float(np.max(predictions_prob)) * 100
        
        return predicted_class, confidence, predictions_prob
        
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")
        with st.expander("🔍 Error details"):
            st.code(str(e))
        return None, 0, None

# ============================================
# LOAD RESOURCES
# ============================================

model = load_model()
class_names = load_class_names()

# ============================================
# SIDEBAR
# ============================================

st.sidebar.header("📊 Model Info")

if model is not None:
    st.sidebar.success("✅ Model loaded")
else:
    st.sidebar.error("❌ Model not loaded")

if class_names is not None:
    st.sidebar.info(f"**Classes:** {len(class_names)}")
else:
    st.sidebar.warning("⚠️ Classes not loaded")

st.sidebar.info("**Type:** CNN")
st.sidebar.info("**Input:** 224×224 px")

st.sidebar.markdown("---")
st.sidebar.caption(f"TensorFlow: {tf.__version__}")
st.sidebar.caption(f"Keras: {keras.__version__}")

# File listing
with st.sidebar.expander("📂 Available Files"):
    files = os.listdir('.')
    model_files = []
    other_files = []
    
    for f in files:
        if f.endswith(('.keras', '.h5', '.json')) and ('model' in f.lower() or 'class' in f.lower()):
            model_files.append(f)
        elif not f.startswith('.') and not f.startswith('__'):
            other_files.append(f)
    
    if model_files:
        st.write("**Model files:**")
        for f in model_files:
            st.success(f"✅ {f}")
    
    if other_files[:3]:
        st.write("**Other files:**")
        for f in other_files[:3]:
            st.text(f"• {f}")

# ============================================
# MAIN APP
# ============================================

if model is not None and class_names is not None:
    
    st.subheader("📤 Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=['jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG'],
        label_visibility="collapsed"
    )
    
    if uploaded_file is not None:
        
        col1, col2 = st.columns(2)
        
        # LEFT: Image
        with col1:
            st.subheader("📷 Uploaded")
            
            try:
                image = Image.open(uploaded_file)
                
                # Convert to RGB
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                
                st.image(image, use_container_width=True)
                st.caption(f"{uploaded_file.name} ({image.size[0]}×{image.size[1]})")
                
            except Exception as e:
                st.error(f"❌ Image error: {str(e)}")
                image = None
        
        # RIGHT: Results
        with col2:
            st.subheader("🔍 Results")
            
            if image is not None:
                
                if st.button("🚀 Predict", type="primary", use_container_width=True):
                    
                    with st.spinner("Analyzing..."):
                        predicted_class, confidence, _ = predict_disease(model, image, class_names)
                    
                    if predicted_class is not None:
                        
                        st.success("✅ Complete!")
                        
                        # Parse class name
                        try:
                            if '___' in predicted_class:
                                plant, disease = predicted_class.split('___', 1)
                                plant = plant.replace('_', ' ')
                                disease = disease.replace('_', ' ')
                            else:
                                plant = "Unknown"
                                disease = predicted_class.replace('_', ' ')
                            
                            # Display results
                            st.markdown(f"### 🌱 {plant}")
                            st.markdown(f"### 🍃 {disease}")
                            st.markdown(f"### 📊 {confidence:.1f}% confidence")
                            
                            st.progress(min(confidence / 100, 1.0))
                            
                            # Interpretation
                            st.markdown("---")
                            if confidence > 85:
                                st.success("🟢 Very high confidence")
                            elif confidence > 70:
                                st.success("🟢 High confidence")
                            elif confidence > 50:
                                st.warning("🟡 Medium confidence")
                            else:
                                st.error("🔴 Low confidence - try better image")
                        
                        except Exception as e:
                            st.error(f"Display error: {str(e)}")
                            st.write(f"**Prediction:** {predicted_class}")
                            st.write(f"**Confidence:** {confidence:.2f}%")
    
    else:
        st.info("👆 Upload an image to start")
        
        st.markdown("---")
        st.markdown("### 📖 Instructions")
        st.markdown("""
        1. Click upload button above
        2. Select a clear plant leaf image
        3. Click "Predict" button
        4. View prediction results
        """)
        
        # Sample predictions
        if os.path.exists('sample_predictions.png'):
            st.markdown("---")
            st.subheader("📸 Sample Predictions")
            st.image('sample_predictions.png', use_container_width=True)
    
    # All classes
    st.markdown("---")
    st.markdown("### 📋 Available Classes")
    
    with st.expander(f"View all {len(class_names)} classes"):
        for idx, cls in enumerate(class_names, 1):
            if '___' in cls:
                plant, disease = cls.split('___', 1)
                st.write(f"{idx}. **{plant.replace('_', ' ')}** - {disease.replace('_', ' ')}")
            else:
                st.write(f"{idx}. {cls}")

else:
    # Error state
    st.error("⚠️ Cannot start - Missing files")
    
    st.markdown("### Required Files")
    st.code("""
    ✓ PlantDiseaseModel.keras (preferred)
    ✓ PlantDiseaseModel.h5 (fallback)
    ✓ class_names.json
    ✓ streamlit_app.py
    """)
    
    st.markdown("### Current Directory")
    files_list = '\n'.join([f"- {f}" for f in os.listdir('.') if not f.startswith('.')])
    st.code(files_list)

# Footer
st.markdown("---")
st.markdown(
    "<center>Made with ❤️ using TensorFlow & Streamlit | Keras 3 Compatible</center>",
    unsafe_allow_html=True
)
