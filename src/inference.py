"""Loading the trained model and running predictions."""
import json

import numpy as np

from . import config


class ModelNotFoundError(Exception):
    """Raised when the trained model or class_names.json is missing/invalid."""


def load_class_names(path=None):
    path = path or config.CLASS_NAMES_PATH
    if not path.exists():
        raise ModelNotFoundError(
            f"Class names file not found: {path}. Run `python train_model.py` first.")
    try:
        names = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(names, list) or not names:
            raise ValueError("expected a non-empty JSON list")
        return names
    except (ValueError, OSError) as exc:
        raise ModelNotFoundError(f"class_names.json is invalid: {exc}") from exc


def load_trained_model(path=None):
    path = path or config.MODEL_PATH
    if not path.exists():
        raise ModelNotFoundError(
            f"Trained model not found: {path}. Run `python train_model.py` first.")
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(path, compile=False)
    except Exception as exc:
        raise ModelNotFoundError(f"The model file could not be loaded: {exc}") from exc


def load_artifacts():
    """Return (model, class_names) after checking they are consistent."""
    class_names = load_class_names()
    model = load_trained_model()
    if model.output_shape[-1] != len(class_names):
        raise ModelNotFoundError(
            "The model and class_names.json do not match "
            f"({model.output_shape[-1]} outputs vs {len(class_names)} class names).")
    return model, class_names


def health_disease_scores(probabilities: dict) -> tuple[float, float]:
    """Return Healthy and combined non-Healthy class scores."""
    healthy_name = config.DISPLAY_NAMES["healthy"]
    healthy_score = probabilities.get(healthy_name, 0.0)
    disease_score = sum(score for name, score in probabilities.items() if name != healthy_name)
    return healthy_score, disease_score


def predict(model, class_names, img_array) -> dict:
    """Run the CNN on a preprocessed (1,224,224,3) array."""
    probs = np.asarray(model.predict(img_array, verbose=0))[0]
    idx = int(np.argmax(probs))
    label = class_names[idx]
    return {
        "index": idx,
        "label": label,
        "display_name": config.display_name(label),
        "confidence": float(probs[idx]),
        "probabilities": {config.display_name(n): float(p) for n, p in zip(class_names, probs)},
    }
