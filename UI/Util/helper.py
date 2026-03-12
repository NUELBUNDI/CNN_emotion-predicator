import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt
import io
import os


# --- Configuration ---
MODEL_PATH = r"C:\Users\Lbundi\Desktop\CNN Doc\model\emotion_classifier_improved.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ['anger', 'disgust', 'fear', 'happy', 'pain', 'sad']

# In MobileNetV2, the final convolutional feature extractor block is often "out_relu"
LAST_CONV_LAYER_NAME = "out_relu" 

# --- Define Caching for the Model Load ---
@st.cache_resource
def load_emotion_model():
    """Load the model once and cache it in memory."""
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            
            # Since our actual model structure wraps MobileNetV2 inside a Functional model with rescaling, 
            # we need to find the base MobileNetV2 layer to attach Grad-CAM to.
            base_model = None
            for layer in model.layers:
                if layer.name == "mobilenetv2_1.00_224":
                    base_model = layer
                    break
            
            if base_model is None:
                st.error("Could not find MobileNetV2 layer within the loaded model.")
                return None, None
                
            return model, base_model
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return None, None
    else:
        st.error(f"Model file not found at {MODEL_PATH}")
        return None, None

# --- Helper Functions ---
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Preprocess the image to fit the model's required input format."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def make_gradcam_heatmap(img_array, full_model, base_model, last_conv_layer_name, pred_index=None):
    """
    Generate the Grad-CAM heatmap based on the MobileNetV2 base model.
    """
    # Create a model that maps the input image to the activations of the last conv layer as well as the output predictions
    grad_model = tf.keras.models.Model(
        base_model.inputs, 
        [base_model.get_layer(last_conv_layer_name).output, base_model.output]
    )

    # We need to compute the gradient of the top predicted class for our input image
    # Note: Because our base model outputs (1, 1280) vectors which are passed to the top layers of full_model,
    # we have to take the input through full_model's dense layers, compute the gradient back to the conv layer.
    
    # Due to the complexity of the composed model, we construct a custom tape approach:
    # 1. We redefine the 'classifier' top mathematically
    
    with tf.GradientTape() as tape:
        # Get the feature map and the pooled base output from base_model
        # We need to manually simulate the sequence: data_augmentation -> rescaling -> base_model
        
        # Apply preprocessing layers (Rescaling)
        # Assuming the scaling layer is right before MobileNetV2 in the full model
        rescaling_layer = full_model.layers[2] # data_aug is [1], rescaling is [2], mobilenet is [3]
        x = rescaling_layer(img_array)

        # Tell tape to watch the intermediate tensor
        tape.watch(x)
        
        # Run base_model
        last_conv_layer_output, pooled_output = grad_model(x)
        
        # Now pass the pooled output through the rest of the full_model
        y = pooled_output
        for layer in full_model.layers[4:]: # Start after mobilenetv2
            y = layer(y)
            
        preds = y
        
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # Compute the gradient of the winning class w.r.t the feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # Average the gradients spatially (mean intensity of the gradient over each feature map channel)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # We multiply each channel in the feature map array by "how important this channel is" with regard to the top class
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize heatmap between 0 and 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def display_gradcam(image_array, heatmap, alpha=0.4):
    """
    Superimpose the heatmap onto the original image.
    """
    # Remove batch dimension if present
    img = image_array[0] if len(image_array.shape) == 4 else image_array
    
    # Rescale heatmap to a range 0-255
    heatmap = np.uint8(255 * heatmap)

    # Use jet colormap to colorize heatmap
    jet = mpl.colormaps.get_cmap("jet")
    
    # Use RGB values of the colormap
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    # Resize heatmap to match original image size
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)

    # Superimpose the heatmap on original image
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
    
    return superimposed_img
