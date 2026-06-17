

import os
import logging
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

_MANUAL_INSTRUCTIONS = (
    "\n========================================================================\n"
    "ACTION REQUIRED -- manual dataset download\n"
    "========================================================================\n\n"
    "Automatic download is unavailable. Follow ONE of these options:\n\n"
    "OPTION 1 (easiest) -- Kaggle direct download (no account needed):\n"
    "  https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition\n"
    "  -> Click the Download button\n"
    "  -> Extract the ZIP -> find the CSV file\n"
    "  -> Rename it to 'data.csv'\n"
    "  -> Place it at: {save_path}\n\n"
    "OPTION 2 -- UCI repository:\n"
    "  https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition\n"
    "  -> Click Download -> extract data.csv -> place at: {save_path}\n\n"
    "After placing the file, re-run your command.\n"
    "========================================================================\n"
)


def _fetch_via_ucimlrepo(save_path):
    """
    Use the official ucimlrepo package to fetch dataset ID 388 and save
    it as a CSV at save_path.  Returns True on success, False otherwise.
    """
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        logger.info("ucimlrepo not installed -- skipping.")
        return False

    try:
        logger.info("Fetching dataset via ucimlrepo (ID=388) ...")
        dataset = fetch_ucirepo(id=388)
        X_df = dataset.data.features
        y_df = dataset.data.targets
        df = X_df.copy()
        df["y"] = y_df.values.ravel()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info("Saved dataset to %s  (%d rows).", save_path, len(df))
        return True
    except Exception as exc:
        logger.warning("ucimlrepo fetch failed (%s): %s", type(exc).__name__, exc)
        return False


def download_dataset(url, save_path):
    """
    Ensure the dataset CSV exists at save_path.

    Tries ucimlrepo first; if unavailable, prints manual instructions.
    The url argument is accepted for interface compatibility but is not
    used directly (the UCI API handles routing internally).
    """
    if os.path.exists(save_path):
        logger.info("Dataset already exists at %s -- skipping download.", save_path)
        return

    if _fetch_via_ucimlrepo(save_path):
        return

    # All automatic methods failed
    print(_MANUAL_INSTRUCTIONS.format(save_path=save_path))
    raise RuntimeError(
        "Could not download the dataset automatically. "
        "See instructions above for manual download options."
    )


def load_raw_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    feature_cols = [c for c in df.columns if c not in ("y",)]
    rename_map = {col: "X{}".format(i + 1) for i, col in enumerate(feature_cols)}
    rename_map["y"] = "y"
    df = df.rename(columns=rename_map)
    return df


def encode_labels(df, mode="binary"):
    """
    Extract feature matrix X and label vector y.

    mode: "binary"     -> seizure (1) vs. non-seizure (0)
          "multiclass" -> 5 classes remapped to 0-4
    """
    feature_cols = [c for c in df.columns if c.startswith("X")]
    X = df[feature_cols].values.astype(np.float32)
    raw_y = df["y"].values

    if mode == "binary":
        y = (raw_y == 1).astype(np.int32)
        logger.info("Binary labels -- seizure: %d | non-seizure: %d",
                    y.sum(), (y == 0).sum())
    elif mode == "multiclass":
        y = (raw_y - 1).astype(np.int32)
        logger.info("Multi-class label distribution: %s",
                    dict(zip(*np.unique(y, return_counts=True))))
    else:
        raise ValueError("Unknown classification_mode: {!r}".format(mode))

    return X, y


def split_dataset(X, y, test_size=0.15, val_size=0.15, seed=42):
    """Stratified split into train / val / test sets."""
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)

    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=relative_val, random_state=seed, stratify=y_tv)

    logger.info("Split sizes -- train: %d | val: %d | test: %d",
                len(y_train), len(y_val), len(y_test))
    return dict(X_train=X_train, X_val=X_val, X_test=X_test,
                y_train=y_train, y_val=y_val, y_test=y_test)


def load_and_prepare_data(cfg):
    """Full pipeline: download -> load -> encode -> split."""
    download_dataset(cfg["url"], cfg["raw_path"])
    df = load_raw_dataframe(cfg["raw_path"])
    X, y = encode_labels(df, mode=cfg.get("classification_mode", "binary"))
    return split_dataset(X, y,
                         test_size=cfg.get("test_size", 0.15),
                         val_size=cfg.get("val_size", 0.15),
                         seed=cfg.get("seed", 42))
