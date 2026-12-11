"""Image preprocessing shared by training data preparation, prediction and Grad-CAM.

Pipeline (identical everywhere):
    open -> fix EXIF orientation -> convert to RGB -> resize to 224x224 (bilinear)
    -> float32 -> divide by 255 (pixel range 0..1)

prepare_dataset.py applies the first steps once and stores 224x224 RGB PNG files,
so the training pipeline only has to divide by 255. Uploaded images go through
exactly the same functions, so train-time and prediction-time inputs match.
"""
import numpy as np
from PIL import Image, ImageOps

from . import config


class InvalidImageError(Exception):
    """Raised when a file cannot be read as an image."""


def load_pil_image(source) -> Image.Image:
    """Load an image from a path or file-like object and return it as RGB."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        with Image.open(source) as im:
            im.load()                           # forces full decode -> detects truncation
            try:
                im = ImageOps.exif_transpose(im)    # honour camera rotation
            except Exception:                       # malformed EXIF metadata: keep the image as is
                pass
            return im.convert("RGB")
    except Exception as exc:                    # PIL raises many different errors
        raise InvalidImageError(
            "The file could not be read as an image. Please upload a valid JPG, JPEG or PNG."
        ) from exc


def resize_image(img: Image.Image) -> Image.Image:
    """Resize to the model input size (width, height)."""
    return img.resize((config.IMG_SIZE[1], config.IMG_SIZE[0]), Image.Resampling.BILINEAR)


def to_model_input(img: Image.Image) -> np.ndarray:
    """224x224 RGB PIL image -> float32 array of shape (1, 224, 224, 3) scaled to 0..1."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def preprocess_image(source):
    """Full pipeline. Returns (resized_pil_image, model_input_array)."""
    resized = resize_image(load_pil_image(source))
    return resized, to_model_input(resized)
