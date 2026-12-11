"""Grad-CAM for the custom CNN.

Steps: forward pass -> score of the predicted class -> gradient of that score with
respect to the feature maps of the final convolution block -> average the gradients
per channel (importance weights) -> weighted sum of the feature maps -> ReLU ->
normalise to 0..1 -> resize to the image and colour it -> blend with the original.
"""
import numpy as np
from PIL import Image
import matplotlib

from . import config


class GradCAMError(Exception):
    """Raised when Grad-CAM cannot be computed."""


def find_last_conv_layer_name(model) -> str:
    """Fallback: name of the last layer whose output is a 4-D feature map."""
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except (AttributeError, RuntimeError):
            continue
    raise GradCAMError("No convolutional feature-map layer found in the model.")


def make_gradcam_heatmap(model, img_array, class_index=None, layer_name=config.GRADCAM_LAYER):
    """Return (heatmap in 0..1 with shape (h, w), class_index used)."""
    import tensorflow as tf

    try:
        try:
            target_layer = model.get_layer(layer_name)
        except ValueError:
            target_layer = model.get_layer(find_last_conv_layer_name(model))

        grad_model = tf.keras.models.Model(model.inputs, [target_layer.output, model.output])
        inputs = tf.convert_to_tensor(img_array, dtype=tf.float32)

        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(inputs, training=False)
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            class_score = preds[:, class_index]

        grads = tape.gradient(class_score, conv_out)
        if grads is None:
            raise GradCAMError("Gradients could not be computed.")

        weights = tf.reduce_mean(grads, axis=(0, 1, 2))            # one weight per channel
        heatmap = tf.squeeze(conv_out[0] @ weights[..., tf.newaxis])
        heatmap = tf.maximum(heatmap, 0)                           # keep positive influence
        max_val = float(tf.reduce_max(heatmap))
        heatmap = heatmap / max_val if max_val > 0 else tf.zeros_like(heatmap)
        return heatmap.numpy(), int(class_index)
    except GradCAMError:
        raise
    except Exception as exc:
        raise GradCAMError(f"Grad-CAM failed: {exc}") from exc


def colorize_heatmap(heatmap: np.ndarray, size) -> Image.Image:
    """Resize a 0..1 heatmap to `size` (width, height) and apply the 'jet' colour map."""
    h8 = np.uint8(np.clip(heatmap, 0, 1) * 255)
    h8 = np.asarray(Image.fromarray(h8).resize(size, Image.Resampling.BICUBIC))
    rgb = matplotlib.colormaps["jet"](h8 / 255.0)[..., :3]
    return Image.fromarray(np.uint8(rgb * 255))


def overlay_heatmap(original: Image.Image, heatmap: np.ndarray, alpha: float = 0.4):
    """Return (coloured heatmap image, overlay image), both the size of `original`."""
    original = original.convert("RGB")
    colored = colorize_heatmap(heatmap, original.size)
    overlay = Image.blend(original, colored, alpha)
    return colored, overlay


def generate_gradcam(model, img_array, original: Image.Image, class_index=None):
    """Compute the heatmap for the predicted class and build the display images."""
    heatmap, used_index = make_gradcam_heatmap(model, img_array, class_index)
    colored, overlay = overlay_heatmap(original, heatmap)
    return {"heatmap": heatmap, "heatmap_image": colored,
            "overlay_image": overlay, "class_index": used_index}
