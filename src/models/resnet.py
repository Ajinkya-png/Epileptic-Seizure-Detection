

import tensorflow as tf
from tensorflow.keras import layers, Model
from .base_model import get_output_layer, compile_model


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _conv_bn(x: tf.Tensor, filters: int, kernel_size: int,
             strides: int = 1, name: str = "") -> tf.Tensor:
    """Conv1D -> BatchNorm (no activation)."""
    x = layers.Conv1D(filters, kernel_size, strides=strides,
                      padding="same", use_bias=False,
                      name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return x


def _residual_block(
    x: tf.Tensor,
    filters: int,
    stride: int = 1,
    name: str = "res",
) -> tf.Tensor:
    """
    Standard two-layer residual block with optional projection shortcut.

      x -> Conv(3) -> BN -> ReLU -> Conv(3) -> BN -> (+shortcut) -> ReLU

    A projection shortcut is added when the number of filters or spatial
    dimension changes (stride > 1).
    """
    shortcut = x

    # First conv
    x = _conv_bn(x, filters, 3, strides=stride, name=f"{name}_c1")
    x = layers.Activation("relu", name=f"{name}_r1")(x)

    # Second conv
    x = _conv_bn(x, filters, 3, strides=1, name=f"{name}_c2")

    # Projection shortcut -- match dimensions if needed
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = _conv_bn(shortcut, filters, 1, strides=stride,
                            name=f"{name}_proj")

    x = layers.Add(name=f"{name}_add")([x, shortcut])
    x = layers.Activation("relu", name=f"{name}_r2")(x)
    return x


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_resnet(
    input_length: int  = 178,
    num_classes:  int  = 2,
    learning_rate: float = 1e-3,
    dropout_rate:  float = 0.3,
    num_blocks:   list  = None,     # blocks per stage, e.g. [2,2,2]
) -> tf.keras.Model:
    """
    Build and compile a 1-D ResNet for EEG classification.

    Parameters
    ----------
    input_length  : EEG time-steps
    num_classes   : 2 binary, >2 multi-class
    learning_rate : Adam LR
    dropout_rate  : dropout before output head
    num_blocks    : list of ints -- residual blocks per stage

    Returns
    -------
    Compiled tf.keras.Model
    """
    if num_blocks is None:
        num_blocks = [2, 2, 2]

    stage_filters = [64, 128, 256]
    if len(num_blocks) != len(stage_filters):
        # Pad or truncate stage_filters to match num_blocks
        stage_filters = (stage_filters * len(num_blocks))[:len(num_blocks)]

    inputs = layers.Input(shape=(input_length, 1), name="eeg_input")

    # Stem
    x = _conv_bn(inputs, 64, kernel_size=7, strides=2, name="stem")
    x = layers.Activation("relu", name="stem_relu")(x)
    x = layers.MaxPooling1D(pool_size=3, strides=2, padding="same",
                            name="stem_pool")(x)

    # Residual stages
    for stage_idx, (n_blocks, filters) in enumerate(zip(num_blocks, stage_filters)):
        stride = 1 if stage_idx == 0 else 2
        for block_idx in range(n_blocks):
            block_stride = stride if block_idx == 0 else 1
            name = f"s{stage_idx+1}_b{block_idx+1}"
            x = _residual_block(x, filters, stride=block_stride, name=name)

    # Global average pooling + classifier
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = get_output_layer(x, num_classes)

    model = Model(inputs=inputs, outputs=outputs, name="ResNet_1D")
    compile_model(model, num_classes, learning_rate)
    return model
