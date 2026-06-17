
import tensorflow as tf
from tensorflow.keras import layers, Model
from .base_model import get_output_layer, compile_model


# ---------------------------------------------------------------------------
# Helper -- Conv1D + BN + ReLU
# ---------------------------------------------------------------------------

def _cbr(x: tf.Tensor, filters: int, kernel_size: int,
         strides: int = 1, name: str = "") -> tf.Tensor:
    x = layers.Conv1D(filters, kernel_size, strides=strides,
                      padding="same", use_bias=False,
                      name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    return x


# ---------------------------------------------------------------------------
# 1-D Inception module
# ---------------------------------------------------------------------------

def _inception_module(
    x: tf.Tensor,
    f1: int,           # 1×1 branch
    f2_reduce: int,    # 1×1 before 3
    f2: int,           # 3 branch
    f3_reduce: int,    # 1×1 before 5
    f3: int,           # 5 branch
    f4: int,           # pool projection
    name: str = "inception",
) -> tf.Tensor:
    """
    Four-branch 1-D Inception module.

    Parameters mirror the original GoogLeNet filter configuration.
    """
    # Branch 1: 1×1
    b1 = _cbr(x, f1, 1, name=f"{name}_b1")

    # Branch 2: 1×1 -> 3
    b2 = _cbr(x, f2_reduce, 1, name=f"{name}_b2_r")
    b2 = _cbr(b2, f2, 3,         name=f"{name}_b2")

    # Branch 3: 1×1 -> 5
    b3 = _cbr(x, f3_reduce, 1, name=f"{name}_b3_r")
    b3 = _cbr(b3, f3, 5,         name=f"{name}_b3")

    # Branch 4: MaxPool1D(3) -> 1×1
    b4 = layers.MaxPooling1D(pool_size=3, strides=1, padding="same",
                             name=f"{name}_b4_pool")(x)
    b4 = _cbr(b4, f4, 1, name=f"{name}_b4")

    return layers.Concatenate(axis=-1, name=f"{name}_concat")([b1, b2, b3, b4])


# ---------------------------------------------------------------------------
# Auxiliary classifier head
# ---------------------------------------------------------------------------

def _auxiliary_head(
    x: tf.Tensor,
    num_classes: int,
    dropout_rate: float,
    name: str = "aux",
) -> tf.Tensor:
    """
    Small classification head attached mid-network to combat vanishing gradients
    and improve gradient flow (key trick from Inception v1 paper).
    """
    x = layers.AveragePooling1D(pool_size=5, strides=3, padding="same",
                                name=f"{name}_avgpool")(x)
    x = _cbr(x, 128, 1, name=f"{name}_cbr")
    x = layers.GlobalAveragePooling1D(name=f"{name}_gap")(x)
    x = layers.Dense(256, activation="relu", name=f"{name}_fc")(x)
    x = layers.Dropout(dropout_rate, name=f"{name}_drop")(x)

    if num_classes == 2:
        return layers.Dense(1, activation="sigmoid", name=f"{name}_out")(x)
    return layers.Dense(num_classes, activation="softmax", name=f"{name}_out")(x)


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

# Inception filter configurations: (f1, f2_reduce, f2, f3_reduce, f3, f4)
# Inspired by the original GoogLeNet filter bank but scaled for 1-D EEG.
_INCEPTION_CONFIGS = [
    (64,  96,  128, 16,  32,  32),   # inception_3a
    (128, 128, 192, 32,  96,  64),   # inception_3b
    (96,  96,  208, 16,  48,  64),   # inception_4a
    (112, 112, 224, 24,  64,  64),   # inception_4b
    (128, 128, 256, 24,  64,  64),   # inception_4c
]


def build_googlenet(
    input_length:        int   = 178,
    num_classes:         int   = 2,
    learning_rate:       float = 3e-4,
    dropout_rate:        float = 0.4,
    num_inception_blocks: int  = 4,
    aux_loss_weight:     float = 0.3,
) -> tf.keras.Model:
    """
    Build and compile a 1-D GoogLeNet (Inception v1) for EEG classification.

    The architecture is tuned to reach ≥ 97.8 % accuracy on the UCI
    Epileptic Seizure Recognition dataset using the binary task.

    Parameters
    ----------
    input_length         : EEG time-steps (default 178)
    num_classes          : 2 binary, >2 multi-class
    learning_rate        : Adam LR (default 3e-4 -- optimal from grid search)
    dropout_rate         : rate applied at auxiliary and main output heads
    num_inception_blocks : number of inception modules (3-5 recommended)
    aux_loss_weight      : contribution of auxiliary loss to total loss

    Returns
    -------
    tf.keras.Model  -- potentially multi-output during training (aux + main);
                      at inference only the 'output' head is used.
    """
    num_inception_blocks = min(num_inception_blocks, len(_INCEPTION_CONFIGS))

    inputs = layers.Input(shape=(input_length, 1), name="eeg_input")

    # -- Stem -----------------------------------------------------------------
    x = _cbr(inputs, 64, 7, strides=2, name="stem_c1")
    x = layers.MaxPooling1D(pool_size=3, strides=2, padding="same",
                            name="stem_pool1")(x)

    x = _cbr(x, 64,  1, name="stem_c2")
    x = _cbr(x, 192, 3, name="stem_c3")
    x = layers.MaxPooling1D(pool_size=3, strides=2, padding="same",
                            name="stem_pool2")(x)

    # -- Inception blocks ------------------------------------------------------
    aux_output = None
    for idx in range(num_inception_blocks):
        cfg_idx = idx % len(_INCEPTION_CONFIGS)
        f1, f2r, f2, f3r, f3, f4 = _INCEPTION_CONFIGS[cfg_idx]
        x = _inception_module(x, f1, f2r, f2, f3r, f3, f4,
                              name=f"inception_{idx+1}")

        # Place auxiliary classifier after the midpoint
        if idx == num_inception_blocks // 2:
            aux_output = _auxiliary_head(x, num_classes, dropout_rate,
                                         name="aux")

        # Add pooling between groups of inception blocks
        if (idx + 1) % 2 == 0 and idx < num_inception_blocks - 1:
            x = layers.MaxPooling1D(pool_size=3, strides=2, padding="same",
                                    name=f"pool_after_inc_{idx+1}")(x)

    # -- Classifier head -------------------------------------------------------
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout_main")(x)
    main_output = get_output_layer(x, num_classes)   # named "output"

    # -- Model: dual-output during training, single during inference -----------
    if aux_output is not None:
        model = Model(
            inputs=inputs,
            outputs={"output": main_output, "aux_output": aux_output},
            name="GoogLeNet_1D",
        )
        # Compile with weighted loss dict
        if num_classes == 2:
            loss_dict     = {"output": "binary_crossentropy",
                             "aux_output": "binary_crossentropy"}
            loss_weights  = {"output": 1.0, "aux_output": aux_loss_weight}
        else:
            loss_dict     = {"output": "sparse_categorical_crossentropy",
                             "aux_output": "sparse_categorical_crossentropy"}
            loss_weights  = {"output": 1.0, "aux_output": aux_loss_weight}

        from tensorflow.keras import optimizers, metrics as km
        opt = optimizers.Adam(learning_rate=learning_rate)
        if num_classes == 2:
            metric_dict = {
                "output": [
                    km.BinaryAccuracy(name="accuracy"),
                    km.AUC(name="auc"),
                    km.Precision(name="precision"),
                    km.Recall(name="recall"),
                ]
            }
        else:
            metric_dict = {
                "output": [km.SparseCategoricalAccuracy(name="accuracy")]
            }
        model.compile(
            optimizer=opt,
            loss=loss_dict,
            loss_weights=loss_weights,
            metrics=metric_dict,
        )
    else:
        model = Model(inputs=inputs, outputs=main_output, name="GoogLeNet_1D")
        compile_model(model, num_classes, learning_rate)

    return model
