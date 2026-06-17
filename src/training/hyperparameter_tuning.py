

import os
import json
import logging
import itertools
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks as tf_callbacks

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Keras Tuner-based search (preferred)
# ---------------------------------------------------------------------------

def _build_googlenet_for_tuner(hp, input_length: int, num_classes: int):
    """HyperModel builder callable used by Keras Tuner."""
    import keras_tuner as kt  # noqa: F401  (optional dependency)
    from src.models.googlenet import build_googlenet

    lr            = hp.Choice("learning_rate", [1e-4, 3e-4, 1e-3, 3e-3])
    dropout_rate  = hp.Choice("dropout_rate",  [0.2, 0.3, 0.4, 0.5])
    n_blocks      = hp.Int("num_inception_blocks", min_value=3, max_value=5)

    return build_googlenet(
        input_length=input_length,
        num_classes=num_classes,
        learning_rate=lr,
        dropout_rate=dropout_rate,
        num_inception_blocks=n_blocks,
        aux_loss_weight=0.3,
    )


def keras_tuner_search(
    X_train, y_train, X_val, y_val,
    input_length: int,
    num_classes:  int,
    cfg: dict,
) -> dict:
    """
    Run Keras Tuner RandomSearch and return best hyperparameters.

    Returns
    -------
    dict with keys: learning_rate, dropout_rate, num_inception_blocks, batch_size
    """
    import keras_tuner as kt

    tuner_dir   = cfg.get("tuner_dir", "results/hp_tuning")
    max_trials  = cfg.get("max_trials", 20)
    objective   = cfg.get("objective", "val_accuracy")

    tuner = kt.RandomSearch(
        hypermodel=lambda hp: _build_googlenet_for_tuner(hp, input_length, num_classes),
        objective=kt.Objective(objective, direction="max"),
        max_trials=max_trials,
        executions_per_trial=cfg.get("executions_per_trial", 1),
        directory=tuner_dir,
        project_name="googlenet_tuning",
        overwrite=False,
    )

    stop_early = tf_callbacks.EarlyStopping(
        monitor="val_accuracy", patience=10, restore_best_weights=True
    )

    # Determine batch sizes to try from config
    batch_sizes = cfg.get("search_space", {}).get("batch_size", [32, 64])

    for bs in batch_sizes:
        tuner.search(
            X_train, _wrap_labels_for_multi_output(tuner.hypermodel, y_train),
            validation_data=(X_val, _wrap_labels_for_multi_output(tuner.hypermodel, y_val)),
            epochs=50,
            batch_size=bs,
            callbacks=[stop_early],
            verbose=0,
        )

    best_hps = tuner.get_best_hyperparameters(1)[0]
    result = {
        "learning_rate":        best_hps.get("learning_rate"),
        "dropout_rate":         best_hps.get("dropout_rate"),
        "num_inception_blocks": best_hps.get("num_inception_blocks"),
        "batch_size":           batch_sizes[0],
    }
    logger.info("Keras Tuner best hyperparameters: %s", result)
    return result


def _wrap_labels_for_multi_output(model_fn, y):
    """Helper: if the built model has multiple outputs, wrap y."""
    # We can't know until we build -- so always provide both keys
    return {"output": y, "aux_output": y}


# ---------------------------------------------------------------------------
# Manual grid search (fallback)
# ---------------------------------------------------------------------------

def manual_grid_search(
    X_train, y_train, X_val, y_val,
    input_length: int,
    num_classes:  int,
    cfg: dict,
) -> dict:
    """
    Exhaustive grid search over the hyperparameter search space defined in
    config.yaml.  Each candidate is trained for a small number of epochs
    (quick evaluation) and the combination with the best val_accuracy wins.

    Returns
    -------
    dict with best hyperparameter values
    """
    from src.models.googlenet import build_googlenet

    search_space = cfg.get("search_space", {})
    lr_list      = search_space.get("learning_rate",        [1e-4, 3e-4, 1e-3])
    bs_list      = search_space.get("batch_size",           [32, 64])
    dr_list      = search_space.get("dropout_rate",         [0.3, 0.4])
    nb_list      = search_space.get("num_inception_blocks", [3, 4])

    tuner_dir = cfg.get("tuner_dir", "results/hp_tuning")
    os.makedirs(tuner_dir, exist_ok=True)

    best_val_acc = -1.0
    best_params  = {}
    results_log  = []

    combos = list(itertools.product(lr_list, bs_list, dr_list, nb_list))
    logger.info("Manual grid search: %d combinations to evaluate.", len(combos))

    for lr, bs, dr, nb in combos:
        tf.keras.backend.clear_session()
        model = build_googlenet(
            input_length=input_length,
            num_classes=num_classes,
            learning_rate=lr,
            dropout_rate=dr,
            num_inception_blocks=nb,
        )

        # Determine label format
        y_tr_fit = {"output": y_train, "aux_output": y_train} \
            if isinstance(model.output, dict) else y_train
        y_va_fit = {"output": y_val, "aux_output": y_val} \
            if isinstance(model.output, dict) else y_val

        cb = [
            tf_callbacks.EarlyStopping(
                monitor="val_accuracy", patience=7, restore_best_weights=True
            )
        ]
        hist = model.fit(
            X_train, y_tr_fit,
            validation_data=(X_val, y_va_fit),
            epochs=40,
            batch_size=bs,
            callbacks=cb,
            verbose=0,
        )

        # Retrieve val_accuracy key (may have prefix in multi-output case)
        val_acc_key = next(
            (k for k in hist.history if "val_" in k and "accuracy" in k
             and "aux" not in k),
            "val_accuracy",
        )
        val_acc = max(hist.history.get(val_acc_key, [0.0]))

        entry = dict(lr=lr, batch_size=bs, dropout=dr,
                     n_inception_blocks=nb, val_accuracy=val_acc)
        results_log.append(entry)
        logger.info("  lr=%.5f bs=%d dr=%.1f nb=%d -> val_acc=%.4f",
                    lr, bs, dr, nb, val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params  = dict(
                learning_rate=lr, batch_size=bs,
                dropout_rate=dr, num_inception_blocks=nb,
            )

    # Save full results log
    log_path = os.path.join(tuner_dir, "grid_search_results.json")
    with open(log_path, "w") as fh:
        json.dump(results_log, fh, indent=2)
    logger.info("Grid search complete. Best params: %s  (val_acc=%.4f)",
                best_params, best_val_acc)
    return best_params


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def run_hyperparameter_search(
    X_train, y_train,
    X_val,   y_val,
    cfg:      dict,
    data_cfg: dict,
) -> dict:
    """
    Run hyperparameter optimisation.

    Tries Keras Tuner first; falls back to manual grid search if
    keras-tuner is not installed.

    Parameters
    ----------
    X_train / X_val  : preprocessed arrays  (N, T, 1)
    y_train / y_val  : integer label arrays
    cfg              : 'hyperparameter_tuning' section from config.yaml
    data_cfg         : 'data' section (for input_length, num_classes)

    Returns
    -------
    best_params : dict with recommended hyperparameter values
    """
    input_length = data_cfg.get("num_features",  178)
    num_classes  = data_cfg.get("num_classes",   2)

    try:
        import keras_tuner  # noqa: F401
        logger.info("Keras Tuner found -- running RandomSearch ...")
        return keras_tuner_search(X_train, y_train, X_val, y_val,
                                  input_length, num_classes, cfg)
    except ImportError:
        logger.warning("keras-tuner not installed. Falling back to manual grid search.")
        return manual_grid_search(X_train, y_train, X_val, y_val,
                                  input_length, num_classes, cfg)
