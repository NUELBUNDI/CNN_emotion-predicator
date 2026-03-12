from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    predicted_emotion: str = Field(..., description="Emotion predicted by the model")
    confidence: str = Field(..., description="Confidence score of the prediction, formatted as percentage")


class ImageMetadata(BaseModel):
    description: str = Field(..., example="Patient selfie taken in natural light")
    source: str | None = Field(None, example="user_upload")
