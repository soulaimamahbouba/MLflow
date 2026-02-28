"""
CNN Model Architecture for CIFAR-10 Classification.

Architecture:
    Conv2D(32,3) -> ReLU ->
    Conv2D(64,3) -> ReLU -> MaxPool2D -> Dropout(0.25) ->
    Conv2D(128,3) -> ReLU -> MaxPool2D -> Dropout(0.25) ->
    Flatten -> Dense(256) -> ReLU -> Dropout(0.5) ->
    Dense(10, softmax)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(
    input_shape: tuple = (32, 32, 3),
    num_classes: int = 10,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build and compile the CNN model for CIFAR-10 classification.

    Args:
        input_shape: Shape of input images (height, width, channels).
        num_classes: Number of output classes.
        learning_rate: Learning rate for the Adam optimizer.

    Returns:
        Compiled Keras model ready for training.
    """
    model = keras.Sequential(
        [
            # Input layer
            layers.Input(shape=input_shape),
            # Block 1: Conv2D(32) -> ReLU
            layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                          name="conv2d_block1"),
            layers.BatchNormalization(name="bn_block1"),
            # Block 2: Conv2D(64) -> ReLU -> MaxPool -> Dropout
            layers.Conv2D(64, (3, 3), padding="same", activation="relu",
                          name="conv2d_block2"),
            layers.BatchNormalization(name="bn_block2"),
            layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_block2"),
            layers.Dropout(0.25, name="dropout_block2"),
            # Block 3: Conv2D(128) -> ReLU -> MaxPool -> Dropout
            layers.Conv2D(128, (3, 3), padding="same", activation="relu",
                          name="conv2d_block3"),
            layers.BatchNormalization(name="bn_block3"),
            layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_block3"),
            layers.Dropout(0.25, name="dropout_block3"),
            # Flatten + Dense
            layers.Flatten(name="flatten"),
            layers.Dense(256, activation="relu", name="dense_256"),
            layers.BatchNormalization(name="bn_dense"),
            layers.Dropout(0.5, name="dropout_dense"),
            # Output
            layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="cifar10_cnn",
    )

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
