

import tensorflow as tf
from tensorflow.keras import layers, Model
from .base_model import get_output_layer, compile_model


def _conv_bn_relu(x: tf.Tensor, filters: int, kernel_size: int,
                  strides: int = 1, padding: str = "same",
                  name: str = "") -> tf.Tensor:
    """Conv1D -> BatchNorm -> ReLU building block."""
    x = layers.Conv1D(filters, kernel_size, strides=strides,
                      padding=padding, use_bias=False,
                      name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    return x


def build_alexnet(
    input_length: int  = 178,
    num_classes:  int  = 2,
    learning_rate: float = 5e-4,
    dropout_rate:  float = 0.4,
) -> tf.keras.Model:
    """
    Build and compile a 1-D AlexNet for EEG classification.

    Parameters
    ----------
    input_length  : EEG time-steps
    num_classes   : 2 binary, >2 multi-class
    learning_rate : Adam LR
    dropout_rate  : applied at both FC layers

    Returns
    -------
    Compiled tf.keras.Model
    """
    inputs = layers.Input(shape=(input_length, 1), name="eeg_input")

    # Block 1 -- large kernel, stride 2 to downsample aggressively
    x = _conv_bn_relu(inputs, 96, kernel_size=11, strides=2, name="b1")
    x = layers.MaxPooling1D(pool_size=3, strides=2, padding="same",
                            name="pool1")(x)

    # Block 2 -- medium kernel
    x = _conv_bn_relu(x, 256, kernel_size=5, name="b2")
    x = layers.MaxPooling1D(pool_size=3, strides=2, padding="same",
                            name="pool2")(x)

    # Block 3 -- small kernels, no pooling
    x = _conv_bn_relu(x, 384, kernel_size=3, name="b3")

    # Block 4
    x = _conv_bn_relu(x, 384, kernel_size=3, name="b4")

    # Block 5 -- final conv + pool
    x = _conv_bn_relu(x, 256, kernel_size=3, name="b5")
    x = layers.MaxPooling1D(pool_size=3, strides=2, padding="same",
                            name="pool5")(x)

    # Fully-connected head
    x = layers.Flatten(name="flatten")(x)

    x = layers.Dense(1024, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout_rate, name="drop1")(x)

    x = layers.Dense(512, activation="relu", name="fc2")(x)
    x = layers.Dropout(dropout_rate, name="drop2")(x)

    outputs = get_output_layer(x, num_classes)

    model = Model(inputs=inputs, outputs=outputs, name="AlexNet_1D")
    compile_model(model, num_classes, learning_rate)
    return model
