from fastapi import APIRouter, File, UploadFile, HTTPException
from ..models import PredictionResponse, ImageMetadata
import numpy as np





# constants (copied from main configuration)
CLASS_NAMES = ['anger', 'disgust', 'fear', 'happy', 'pain', 'sad']

from ..utils.preprocessing import preprocess_image
from ..services.prediction import predict_emotion_from_array



router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)

async def predict_emotion(file: UploadFile = File(...)):

    """Predict emotion from image file."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    try:

        contents         = await file.read()
        processed_image = preprocess_image(contents)

        predicted_idx, confidence_value = predict_emotion_from_array(processed_image)

        return PredictionResponse(
            predicted_emotion=CLASS_NAMES[predicted_idx],
            confidence=f"{confidence_value:.2%}"
        )

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

