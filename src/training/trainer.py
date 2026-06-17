

import os
import json
import logging
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks as tf_callbacks

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Seed utility
# ---------------------------------------------------------------------------

def set_global_seed(seed: int = 42) -> None:
    """Make training reproducible."""
    import random, os
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Class-weight computation
# ---------------------------------------------------------------------------

def compute_weights(y_train: np.ndarray) -> dict:
    """Return a class_weight dict balanced for the training labels."""
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    cw = {int(c): float(w) for c, w in zip(classes, weights)}
    logger.info("Class weights: %s", cw)
    return cw


# ---------------------------------------------------------------------------
# Callback factory
# ---------------------------------------------------------------------------

def build_callbacks(
    model_name:     str,
    checkpoint_dir: str,
    log_dir:        str,
    patience:       int   = 15,
    lr_patience:    int   = 8,
    lr_factor:      float = 0.5,
    min_lr:         float = 1e-6,
) -> list:
    """
    Assemble the standard callback stack.

    Returns
    -------
    List of tf.keras.callbacks.Callback
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    ckpt_path = os.path.join(checkpoint_dir, f"{model_name}_best.keras")
    tb_path   = os.path.join(log_dir, model_name)

    return [
        # Save the epoch with the best val_accuracy
        tf_callbacks.ModelCheckpoint(
            filepath=ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        # Stop early if val_accuracy doesn't improve
        tf_callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            mode="max",
            verbose=1,
            restore_best_weights=True,
        ),
        # Reduce LR on plateau
        tf_callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=lr_factor,
            patience=lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
        # TensorBoard logs
        tf_callbacks.TensorBoard(
            log_dir=tb_path,
            histogram_freq=0,
            update_freq="epoch",
        ),
        # CSV logger for manual inspection
        tf_callbacks.CSVLogger(
            os.path.join(log_dir, f"{model_name}_training.csv"),
            append=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Label preparation (handles GoogLeNet dual output)
# ---------------------------------------------------------------------------

def _prepare_labels(model: tf.keras.Model, y: np.ndarray) -> object:
    """
    If the model has multiple outputs (GoogLeNet auxiliary classifier),
    wrap y into a dict so Keras receives labels for each output head.
    """
    if isinstance(model.output, dict):
        return {"output": y, "aux_output": y}
    return y


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_model(
    model:        tf.keras.Model,
    model_name:   str,
    X_train:      np.ndarray,
    y_train:      np.ndarray,
    X_val:        np.ndarray,
    y_val:        np.ndarray,
    training_cfg: dict,
    model_cfg:    dict,
    results_dir:  str = "results",
) -> dict:
    """
    Train a single model and return its training history.

    Parameters
    ----------
    model        : compiled tf.keras.Model
    model_name   : string key, e.g. 'googlenet'
    X_train/val  : preprocessed feature arrays  (N, T, 1)
    y_train/val  : integer label arrays
    training_cfg : global training config dict
    model_cfg    : per-model config dict (may override batch_size/epochs)
    results_dir  : root results directory

    Returns
    -------
    history_dict : dict -- training history (loss/accuracy per epoch)
    """
    # -- Resolve hyper-params (model-level overrides global defaults) ----------
    batch_size = model_cfg.get("batch_size", training_cfg.get("batch_size", 64))
    epochs     = model_cfg.get("epochs",     training_cfg.get("epochs",     100))

    checkpoint_dir = training_cfg.get("checkpoint_dir", os.path.join(results_dir, "models"))
    log_dir        = training_cfg.get("log_dir",        os.path.join(results_dir, "logs"))

    # -- Class weights ---------------------------------------------------------
    mode = training_cfg.get("class_weight_mode", "balanced")
    class_weight = compute_weights(y_train) if mode == "balanced" else None

    # -- Wrap labels for multi-output models -----------------------------------
    y_train_fit = _prepare_labels(model, y_train)
    y_val_fit   = _prepare_labels(model, y_val)

    # -- Callbacks -------------------------------------------------------------
    cbs = build_callbacks(
        model_name=model_name,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        patience=training_cfg.get("early_stopping_patience", 15),
        lr_patience=training_cfg.get("reduce_lr_patience", 8),
        lr_factor=training_cfg.get("reduce_lr_factor", 0.5),
        min_lr=training_cfg.get("min_lr", 1e-6),
    )

    logger.info(
        "Training %s -- epochs=%d, batch=%d, train_samples=%d",
        model_name.upper(), epochs, batch_size, len(y_train),
    )

    # -- Fit -------------------------------------------------------------------
    history = model.fit(
        X_train, y_train_fit,
        validation_data=(X_val, y_val_fit),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cbs,
        class_weight=class_weight,
        verbose=1,
    )

    # -- Persist history -------------------------------------------------------
    history_dict = {k: [float(v) for v in vals]
                    for k, vals in history.history.items()}
    history_path = os.path.join(log_dir, f"{model_name}_history.json")
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    with open(history_path, "w") as fh:
        json.dump(history_dict, fh, indent=2)
    logger.info("Saved training history to %s", history_path)

    return history_dict


# ---------------------------------------------------------------------------
# Convenience: load best checkpoint
# ---------------------------------------------------------------------------

def load_best_model(model_name: str, checkpoint_dir: str) -> tf.keras.Model:
    """Load the best saved checkpoint for a given model."""
    path = os.path.join(checkpoint_dir, f"{model_name}_best.keras")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No checkpoint found at {path}")
    logger.info("Loading best checkpoint from %s", path)
    return tf.keras.models.load_model(path)
