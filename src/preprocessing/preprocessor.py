

import logging
from typing import Optional, Tuple
import numpy as np
from scipy.signal import butter, filtfilt

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Bandpass filter
# ---------------------------------------------------------------------------

def _bandpass_filter(signal_1d: np.ndarray, low: float, high: float, fs: float) -> np.ndarray:
    """Apply a 4th-order zero-phase Butterworth bandpass filter to a single sample."""
    nyq = 0.5 * fs
    low_norm  = np.clip(low  / nyq, 1e-4, 0.999)
    high_norm = np.clip(high / nyq, 1e-4, 0.999)
    if low_norm >= high_norm:
        return signal_1d   # degenerate range -- skip
    b, a = butter(4, [low_norm, high_norm], btype="band")
    return filtfilt(b, a, signal_1d).astype(np.float32)


def apply_bandpass_filter(X: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Apply bandpass filter to every sample in X.

    Parameters
    ----------
    X   : (N, T) float32 array
    cfg : preprocessing config dict

    Returns
    -------
    X_filt : (N, T) float32 array
    """
    low  = cfg.get("bandpass_low",  0.5)
    high = cfg.get("bandpass_high", 40.0)
    fs   = cfg.get("sample_rate",   173.61)

    logger.info("Applying %.1f-%.1f Hz bandpass filter (fs=%.2f Hz) ...", low, high, fs)
    X_filt = np.stack([_bandpass_filter(x, low, high, fs) for x in X])
    return X_filt


# ---------------------------------------------------------------------------
# 2. Per-sample z-score normalization
# ---------------------------------------------------------------------------

def normalize_per_sample(X: np.ndarray) -> np.ndarray:
    """
    Z-score normalise each sample independently:
      x_norm = (x - mean(x)) / (std(x) + eps)
    """
    eps = 1e-8
    mean = X.mean(axis=1, keepdims=True)
    std  = X.std(axis=1,  keepdims=True)
    return ((X - mean) / (std + eps)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Gaussian noise augmentation
# ---------------------------------------------------------------------------

def augment_with_noise(
    X_train: np.ndarray,
    y_train: np.ndarray,
    noise_std: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Double the training set by appending noise-perturbed copies.

    Parameters
    ----------
    X_train   : (N, T) array
    y_train   : (N,)   label array
    noise_std : std-dev of Gaussian noise (in normalised units)
    rng       : numpy random generator (for reproducibility)

    Returns
    -------
    X_aug, y_aug : augmented arrays
    """
    if rng is None:
        rng = np.random.default_rng(42)

    noise = rng.normal(0.0, noise_std, size=X_train.shape).astype(np.float32)
    X_noisy = X_train + noise
    X_aug = np.concatenate([X_train, X_noisy], axis=0)
    y_aug = np.concatenate([y_train, y_train], axis=0)

    # Shuffle augmented set
    idx = rng.permutation(len(y_aug))
    logger.info("Augmented training set: %d -> %d samples.", len(y_train), len(y_aug))
    return X_aug[idx], y_aug[idx]


# ---------------------------------------------------------------------------
# 4. Channel dimension expansion
# ---------------------------------------------------------------------------

def expand_channel_dim(X: np.ndarray) -> np.ndarray:
    """Reshape (N, T) -> (N, T, 1) for Conv1D input."""
    return X[..., np.newaxis]


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------

def preprocess(
    splits: dict,
    cfg: dict,
    seed: int = 42,
) -> dict:
    """
    Apply the full preprocessing pipeline to train/val/test splits.

    Parameters
    ----------
    splits : dict with X_train, X_val, X_test, y_train, y_val, y_test
    cfg    : 'preprocessing' section from config.yaml
    seed   : random seed

    Returns
    -------
    processed : same keys but preprocessed arrays
    """
    X_train = splits["X_train"].copy()
    X_val   = splits["X_val"].copy()
    X_test  = splits["X_test"].copy()
    y_train = splits["y_train"].copy()
    y_val   = splits["y_val"].copy()
    y_test  = splits["y_test"].copy()

    # Step 1 -- Bandpass filter
    if cfg.get("apply_bandpass", True):
        X_train = apply_bandpass_filter(X_train, cfg)
        X_val   = apply_bandpass_filter(X_val,   cfg)
        X_test  = apply_bandpass_filter(X_test,  cfg)

    # Step 2 -- Normalize
    if cfg.get("normalize", True):
        logger.info("Applying per-sample z-score normalisation ...")
        X_train = normalize_per_sample(X_train)
        X_val   = normalize_per_sample(X_val)
        X_test  = normalize_per_sample(X_test)

    # Step 3 -- Augment training set
    if cfg.get("add_noise_augment", True):
        rng = np.random.default_rng(seed)
        X_train, y_train = augment_with_noise(
            X_train, y_train,
            noise_std=cfg.get("noise_std", 0.05),
            rng=rng,
        )

    # Step 4 -- Add channel dimension
    X_train = expand_channel_dim(X_train)
    X_val   = expand_channel_dim(X_val)
    X_test  = expand_channel_dim(X_test)

    logger.info(
        "Preprocessing done -- shapes: train %s | val %s | test %s",
        X_train.shape, X_val.shape, X_test.shape,
    )

    return dict(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
    )
