

import tensorflow as tf
from tensorflow.keras import layers, optimizers, losses, metrics


def get_output_layer(x: tf.Tensor, num_classes: int) -> tf.Tensor:
    """
    Build the final output layer.

    Binary      -> single sigmoid neuron  (num_classes == 2 treated as binary)
    Multi-class -> softmax over num_classes neurons
    """
    if num_classes == 2:
        return layers.Dense(1, activation="sigmoid", name="output")(x)
    return layers.Dense(num_classes, activation="softmax", name="output")(x)


def compile_model(
    model: tf.keras.Model,
    num_classes: int,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Compile model with Adam optimizer and appropriate loss.

    Metrics tracked: accuracy, AUC (for binary), precision, recall.
    """
    opt = optimizers.Adam(learning_rate=learning_rate)

    if num_classes == 2:
        loss = losses.BinaryCrossentropy()
        metric_list = [
            metrics.BinaryAccuracy(name="accuracy"),
            metrics.AUC(name="auc"),
            metrics.Precision(name="precision"),
            metrics.Recall(name="recall"),
        ]
    else:
        loss = losses.SparseCategoricalCrossentropy()
        metric_list = [
            metrics.SparseCategoricalAccuracy(name="accuracy"),
        ]

    model.compile(optimizer=opt, loss=loss, metrics=metric_list)
    return model
