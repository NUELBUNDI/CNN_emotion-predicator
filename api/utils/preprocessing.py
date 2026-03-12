import io
import numpy as np
from PIL import Image

# Constants may still be defined in main or passed in


def preprocess_image(image_bytes: bytes, img_size=(224, 224)) -> np.ndarray:
    """Preprocess the image to fit the model's required input format.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        img_size: Tuple with desired width/height.

    Returns:
        Numpy array suitable for model inference.
    """
    try:
        # Open the image from bytes
        img = Image.open(io.BytesIO(image_bytes))

        # Ensure image is RGB (not Grayscale or RGBA)
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize to match the target dimensions
        img = img.resize(img_size)

        # Convert to numpy array
        img_array = np.array(img)

        # Add the batch dimension (model expects (batch_size, 224, 224, 3))
        img_array = np.expand_dims(img_array, axis=0)

        return img_array
    except Exception as e:
        raise ValueError(f"Invalid image format or corrupted data: {e}")
