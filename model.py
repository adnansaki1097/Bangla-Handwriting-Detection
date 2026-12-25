"""CNN architecture with a built-in data-augmentation block.

Optimized for Bangla handwritten character recognition across 84 classes.
Keras augmentation layers are active only during training; at inference time
(model.predict / evaluate) they pass the input through unchanged.
Flips are deliberately NOT used: a mirrored Bangla character is a different (or invalid) character.
"""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def augmentation_block(name: str = "augmentation") -> keras.Sequential:
    """Subtle, character-preserving augmentation suitable for complex script recognition."""
    return keras.Sequential(
        [
            layers.RandomRotation(0.03, fill_mode="constant", fill_value=0.0),            # ~10 degrees
            layers.RandomTranslation(0.05, 0.05, fill_mode="constant", fill_value=0.0),   # shift up to 5%
            layers.RandomZoom((-0.08, 0.08), fill_mode="constant", fill_value=0.0),      # subtle zoom
        ],
        name=name,
    )


def _conv_block(x, filters: int):
    """Two 3x3 convolutions with BatchNormalization and ReLU, followed by MaxPooling."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.85)(x)
        x = layers.ReLU()(x)
    return layers.MaxPooling2D()(x)


def build_cnn(num_classes: int = 84, img_size: int = 64, augment: bool = True) -> keras.Model:
    inputs = keras.Input((img_size, img_size, 1), name="image")  # raw pixel values 0-255
    x = layers.Rescaling(1.0 / 255)(inputs)
    if augment:
        x = augmentation_block()(x)

    # 3 Hierarchical Feature Extraction Blocks: 64x64 -> 32x32 -> 16x16 -> 8x8
    x = _conv_block(x, 32)
    x = _conv_block(x, 64)
    x = _conv_block(x, 128)

    # Dense Classification Head with regularized representation
    x = layers.Flatten()(x)
    x = layers.Dense(512, use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.85)(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.85)(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.25)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inputs, outputs, name="bangla_cnn_aug" if augment else "bangla_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k=min(3, num_classes), name="top3")],
    )
    return model


if __name__ == "__main__":
    build_cnn(84).summary()
