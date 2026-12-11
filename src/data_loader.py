"""tf.data pipelines for the prepared (already 224x224 RGB) train/val/test folders."""
from pathlib import Path

from . import config


def get_class_names(split_dir=None):
    """Class names = sorted sub-folders of the training split."""
    split_dir = Path(split_dir or config.SPLIT_DIR)
    train_dir = split_dir / "train"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"{train_dir} not found. Run `python prepare_dataset.py` first.")
    return sorted(p.name for p in train_dir.iterdir() if p.is_dir())


def count_images(split: str, class_names, split_dir=None):
    split_dir = Path(split_dir or config.SPLIT_DIR)
    return {c: sum(1 for f in (split_dir / split / c).glob("*") if f.is_file())
            for c in class_names}


def build_augmentation():
    """Moderate augmentation, used on the training set only."""
    from tensorflow import keras
    from tensorflow.keras import layers
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.04),                    # about +/- 14 degrees
        layers.RandomZoom(0.10),
        layers.RandomTranslation(0.10, 0.10),           # small width/height shift
    ], name="augmentation")


def make_dataset(split: str, class_names, batch_size=config.BATCH_SIZE, training=False,
                 split_dir=None):
    import tensorflow as tf
    split_dir = Path(split_dir or config.SPLIT_DIR)
    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir / split,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        color_mode="rgb",
        image_size=config.IMG_SIZE,
        batch_size=batch_size,
        shuffle=training,
        seed=config.SEED,
        interpolation="bilinear",
    )
    auto = tf.data.AUTOTUNE
    # Rescale pixels to 0..1 (same as preprocessing.to_model_input)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=auto)
    if training:
        augment = build_augmentation()
        ds = ds.map(lambda x, y: (tf.clip_by_value(augment(x, training=True), 0.0, 1.0), y),
                    num_parallel_calls=auto)
    return ds.prefetch(auto)
