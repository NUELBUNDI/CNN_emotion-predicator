import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt
import io
import os

from Util.helper import load_emotion_model, preprocess_image, make_gradcam_heatmap, display_gradcam, CLASS_NAMES, LAST_CONV_LAYER_NAME


# --- Set Page Config ---
st.set_page_config(page_title="Emotion Tracking App", page_icon="🎭",layout="centered")


st.title("🎭 Live Emotion Classification (with Grad-CAM)")
st.write("Take a picture completely offline to gauge your emotion and see *why* the AI chose it!")

# 1. Load Model safely
with st.spinner("Loading AI model..."):
    model, base_model = load_emotion_model()

if model is None:
    st.stop() # Abort execution if model fails to load
    
st.success("Model loaded successfully!")

# 2. Add Image Input
input_method = st.radio("Choose input method:", ("Upload Image", "Use Camera"))

captured_image = None
if input_method == "Upload Image":
    captured_image = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
else:
    captured_image = st.camera_input("Take a picture")

# 3. Handle Prediction upon Capture
if captured_image is not None:
        st.write("### Analyzing Image...")
        image_bytes = captured_image.getvalue()
        
        try:
            # Preprocess
            processed_image = preprocess_image(image_bytes)
            
            # Predict
            with st.spinner("Calculating Emotion..."):
                predictions = model.predict(processed_image, verbose=0)
                
            predicted_idx = np.argmax(predictions, axis=1)[0]
            confidence_score = float(np.max(predictions))
            predicted_emotion = CLASS_NAMES[predicted_idx]
            
            # Grad-CAM Generation
            with st.spinner("Generating Grad-CAM Heatmap..."):
                heatmap = make_gradcam_heatmap(processed_image, model, base_model, LAST_CONV_LAYER_NAME, predicted_idx)
                cam_image = display_gradcam(processed_image, heatmap)
            
            # --- Display Results ---
            st.write("---")
            
            # Side-by-side Layout
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("#### Captured Image")
                st.image(captured_image, use_column_width=True)
                
            with col2:
                st.write("#### Grad-CAM Heatmap")
                st.image(cam_image, use_column_width=True, caption="Areas the AI focused on")


            
            # Display prominent success metric
            st.metric(label="Predicted Emotion", value=predicted_emotion.capitalize(), delta=f"{confidence_score:.2%} Confidence", delta_color="normal")
            
            st.write("### Detailed Confidence Scores")
            # Iterate and display all scores cleanly
            for i, class_name in enumerate(CLASS_NAMES):
                score = float(predictions[0][i])
                st.progress(score, text=f"{class_name.capitalize()}: {score:.2%}")
                
        except Exception as e:


            import traceback
            st.error(f"Error processing the image: {e}")
            st.error(traceback.format_exc())

