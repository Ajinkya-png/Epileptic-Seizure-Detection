

import tensorflow as tf
from tensorflow.keras import layers, Model
from .base_model import get_output_layer, compile_model


def build_lenet(
    input_length: int = 178,
    num_classes:  int = 2,
    learning_rate: float = 1e-3,
    dropout_rate:  float = 0.3,
) -> tf.keras.Model:
    """
    Build and compile a LeNet-5 model for 1-D EEG classification.

    Parameters
    ----------
    input_length  : number of EEG time-steps (default 178)
    num_classes   : 2 for binary, >2 for multi-class
    learning_rate : initial Adam learning rate
    dropout_rate  : dropout applied before the output head

    Returns
    -------
    Compiled tf.keras.Model
    """
    inputs = layers.Input(shape=(input_length, 1), name="eeg_input")

    # C1 -- first convolutional layer
    x = layers.Conv1D(6, kernel_size=5, padding="same", activation="tanh",
                      name="C1")(inputs)

    # S2 -- average pooling
    x = layers.AveragePooling1D(pool_size=2, name="S2")(x)

    # C3 -- second convolutional layer
    x = layers.Conv1D(16, kernel_size=5, padding="valid", activation="tanh",
                      name="C3")(x)

    # S4 -- average pooling
    x = layers.AveragePooling1D(pool_size=2, name="S4")(x)

    # C5 -- third convolutional layer (acts as a fully-connected layer)
    x = layers.Conv1D(120, kernel_size=5, padding="same", activation="tanh",
                      name="C5")(x)

    # Flatten
    x = layers.Flatten(name="flatten")(x)

    # F6 -- fully connected
    x = layers.Dense(84, activation="tanh", name="F6")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)

    # Output head
    outputs = get_output_layer(x, num_classes)

    model = Model(inputs=inputs, outputs=outputs, name="LeNet5_1D")
    compile_model(model, num_classes, learning_rate)
    return model
