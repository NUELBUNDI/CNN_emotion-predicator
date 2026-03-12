import os
import tensorflow as tf
import numpy as np

MODEL_PATH = r"C:\Users\Lbundi\Desktop\CNN Doc\model\emotion_classifier_mobilenet_v2_better.keras"

# global model instance
_model = None


def load_model():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def predict_emotion_from_array(processed_image: np.ndarray):
    
    """Run inference on preprocessed image array and return (idx, confidence).
    Throws ValueError if model not loaded.
    """
    model = load_model()
    if model is None:
        raise ValueError("Model not available")
    preds = model.predict(processed_image, verbose=0)
    idx = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    return idx, confidence
