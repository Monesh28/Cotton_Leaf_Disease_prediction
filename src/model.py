"""Custom CNN (no pretrained weights).

Input(224,224,3)
 -> [Conv3x3 -> BatchNorm -> ReLU -> MaxPool] x3
 -> Conv3x3 -> BatchNorm -> ReLU          (final convolution block, used by Grad-CAM)
 -> GlobalAveragePooling -> Dense(128, ReLU) -> Dropout(0.5) -> Dense(4, softmax)
"""
from . import config


def build_model(num_classes: int = 4,
                input_shape=(config.IMG_SIZE[0], config.IMG_SIZE[1], config.IMG_CHANNELS),
                filters=(32, 64, 128, 256),
                dense_units: int = 128,
                dropout: float = 0.5):
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = inputs
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.Activation("relu", name=f"relu{i}")(x)
        if i < len(filters):                       # no pooling after the final block
            x = layers.MaxPooling2D(pool_size=2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="cotton_cnn")


def compile_model(model, learning_rate: float = 1e-3):
    from tensorflow import keras
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",       # labels are one-hot encoded
        metrics=["accuracy"],
    )
    return model
