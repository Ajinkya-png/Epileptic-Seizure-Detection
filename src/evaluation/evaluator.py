

import os
import json
import logging
from typing import List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # non-interactive backend for scripts
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score,
)

logger = logging.getLogger(__name__)

# -- Plot style ---------------------------------------------------------------
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_predictions(model: tf.keras.Model, X_test: np.ndarray):
    """
    Return probability scores and binary/class predictions.

    Handles single-output and multi-output (GoogLeNet auxiliary) models.
    """
    raw = model.predict(X_test, verbose=0)

    # Multi-output dict -> take the main 'output' head
    if isinstance(raw, dict):
        raw = raw["output"]
    elif isinstance(raw, (list, tuple)):
        raw = raw[0]

    proba = raw.squeeze()          # (N,) probabilities (binary) or (N, C) softmax

    if proba.ndim == 1:            # binary sigmoid
        y_pred_prob  = proba
        y_pred_class = (proba >= 0.5).astype(int)
    else:                          # multi-class softmax
        y_pred_prob  = proba.max(axis=1)
        y_pred_class = proba.argmax(axis=1)

    return proba, y_pred_class


def _false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """FPR = FP / (FP + TN)."""
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, _, _ = cm.ravel()
        return float(fp / (fp + tn + 1e-9))
    # Multi-class: return macro-average FPR
    fprs = []
    n = cm.shape[0]
    for i in range(n):
        fp_i = cm[:, i].sum() - cm[i, i]
        tn_i = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fprs.append(fp_i / (fp_i + tn_i + 1e-9))
    return float(np.mean(fprs))


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model:      tf.keras.Model,
    model_name: str,
    X_test:     np.ndarray,
    y_test:     np.ndarray,
    plots_dir:  str,
    class_names: list = None,
) -> dict:
    """
    Evaluate a trained model and produce all visualisations.

    Parameters
    ----------
    model       : trained tf.keras.Model
    model_name  : string label, e.g. 'googlenet'
    X_test      : (N, T, 1) array
    y_test      : (N,) integer labels
    plots_dir   : directory for saving PNG figures
    class_names : optional list of class name strings

    Returns
    -------
    metrics : dict with scalar performance metrics
    """
    os.makedirs(plots_dir, exist_ok=True)

    if class_names is None:
        n_cls = len(np.unique(y_test))
        class_names = [f"Class {i}" for i in range(n_cls)]

    proba, y_pred = _get_predictions(model, X_test)

    # -- Scalar metrics --------------------------------------------------------
    avg = "binary" if len(class_names) == 2 else "macro"
    acc       = accuracy_score(y_test, y_pred)
    prec      = precision_score(y_test, y_pred, average=avg, zero_division=0)
    rec       = recall_score(   y_test, y_pred, average=avg, zero_division=0)
    f1        = f1_score(       y_test, y_pred, average=avg, zero_division=0)
    fpr_val   = _false_positive_rate(y_test, y_pred)

    # AUC  -- binary: use proba directly; multi-class: needs one-hot
    try:
        if len(class_names) == 2:
            auc = roc_auc_score(y_test, proba)
        else:
            auc = roc_auc_score(y_test, proba,
                                multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")

    metrics = dict(
        model=model_name,
        accuracy=round(acc,  4),
        precision=round(prec, 4),
        recall=round(rec,   4),
        f1_score=round(f1,    4),
        auc=round(auc,    4),
        false_positive_rate=round(fpr_val, 4),
    )
    logger.info("[%s] acc=%.4f prec=%.4f rec=%.4f F1=%.4f AUC=%.4f FPR=%.4f",
                model_name.upper(),
                acc, prec, rec, f1, auc, fpr_val)

    # -- Confusion matrix ------------------------------------------------------
    _plot_confusion_matrix(y_test, y_pred, model_name, class_names, plots_dir)

    # -- ROC curve (binary only) -----------------------------------------------
    if len(class_names) == 2:
        _plot_roc_curve(y_test, proba, model_name, plots_dir)
        _plot_pr_curve( y_test, proba, model_name, plots_dir)

    return metrics


# ---------------------------------------------------------------------------
# Individual plots
# ---------------------------------------------------------------------------

def _plot_confusion_matrix(y_true, y_pred, model_name, class_names, plots_dir):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Confusion Matrix -- {model_name.upper()}", fontsize=14)

    for ax, data, fmt, title in zip(
        axes,
        [cm,      cm_norm],
        ["d",     ".2%"],
        ["Count", "Normalised"],
    ):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    path = os.path.join(plots_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("Saved confusion matrix -> %s", path)


def _plot_roc_curve(y_true, y_score, model_name, plots_dir):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_val      = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc_val:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve -- {model_name.upper()}")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(plots_dir, f"{model_name}_roc_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("Saved ROC curve -> %s", path)


def _plot_pr_curve(y_true, y_score, model_name, plots_dir):
    prec_vals, rec_vals, _ = precision_recall_curve(y_true, y_score)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(rec_vals, prec_vals, lw=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve -- {model_name.upper()}")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(plots_dir, f"{model_name}_pr_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("Saved PR curve -> %s", path)


# ---------------------------------------------------------------------------
# Training history plot
# ---------------------------------------------------------------------------

def plot_training_history(history: dict, model_name: str, plots_dir: str) -> None:
    """
    Plot train/val loss and accuracy curves from a history dict.

    Parameters
    ----------
    history    : dict returned by trainer.train_model (or loaded JSON)
    model_name : string label
    plots_dir  : output directory
    """
    os.makedirs(plots_dir, exist_ok=True)

    # Identify the correct keys (multi-output models have 'output_accuracy', etc.)
    acc_key     = next((k for k in history if "accuracy" in k and "val" not in k
                        and "aux" not in k), None)
    val_acc_key = next((k for k in history if "val_" in k and "accuracy" in k
                        and "aux" not in k), None)
    loss_key     = next((k for k in history if k == "loss"), "loss")
    val_loss_key = next((k for k in history if k == "val_loss"), "val_loss")

    epochs = range(1, len(history.get(loss_key, [])) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training History -- {model_name.upper()}", fontsize=14)

    # Loss
    if loss_key in history:
        ax1.plot(epochs, history[loss_key],     label="Train loss")
    if val_loss_key in history:
        ax1.plot(epochs, history[val_loss_key], label="Val loss", linestyle="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss"); ax1.legend(); ax1.grid(True, alpha=0.3)

    # Accuracy
    if acc_key and acc_key in history:
        ax2.plot(epochs, history[acc_key],     label="Train accuracy")
    if val_acc_key and val_acc_key in history:
        ax2.plot(epochs, history[val_acc_key], label="Val accuracy", linestyle="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy"); ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(plots_dir, f"{model_name}_training_history.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("Saved training history plot -> %s", path)


# ---------------------------------------------------------------------------
# Multi-model comparison
# ---------------------------------------------------------------------------

def compare_all_models(
    results:        List[dict],
    baseline_model: str,
    plots_dir:      str,
    reports_dir:    str,
) -> pd.DataFrame:
    """
    Build a comparison table and bar-chart for all models.

    Parameters
    ----------
    results        : list of metric dicts (one per model)
    baseline_model : name of the FP-rate reference model
    plots_dir      : directory for the comparison bar chart PNG
    reports_dir    : directory for the CSV report

    Returns
    -------
    df : pandas DataFrame comparison table
    """
    os.makedirs(plots_dir,   exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    df = pd.DataFrame(results).set_index("model")

    # -- FP-rate improvement vs. baseline -------------------------------------
    if baseline_model in df.index:
        baseline_fpr = df.loc[baseline_model, "false_positive_rate"]
        df["fp_reduction_vs_baseline_%"] = (
            (baseline_fpr - df["false_positive_rate"]) / (baseline_fpr + 1e-9) * 100
        ).round(2)
    else:
        df["fp_reduction_vs_baseline_%"] = float("nan")

    # -- Save CSV --------------------------------------------------------------
    csv_path = os.path.join(reports_dir, "model_comparison.csv")
    df.to_csv(csv_path)
    logger.info("Saved comparison table -> %s", csv_path)

    # -- Bar chart -------------------------------------------------------------
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "auc"]
    df_plot = df[metrics_to_plot].reset_index()
    df_melt = df_plot.melt(id_vars="model", var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(13, 6))
    x     = np.arange(len(df_melt["model"].unique()))
    width = 0.15
    models_list  = df_melt["model"].unique()
    metrics_list = metrics_to_plot

    for i, metric in enumerate(metrics_list):
        vals = [df.loc[m, metric] if m in df.index else 0 for m in models_list]
        offset = (i - len(metrics_list) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=metric.replace("_", " ").title(),
                      color=COLORS[i % len(COLORS)], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(models_list, rotation=15)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison -- Epileptic Seizure Detection")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(plots_dir, "model_comparison_bar.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("Saved comparison bar chart -> %s", path)

    # -- FPR comparison --------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    fpr_vals = [df.loc[m, "false_positive_rate"] if m in df.index else 0
                for m in models_list]
    bars2 = ax2.bar(models_list, fpr_vals,
                    color=[COLORS[i % len(COLORS)] for i in range(len(models_list))],
                    alpha=0.85)
    for bar, val in zip(bars2, fpr_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("False Positive Rate")
    ax2.set_title("False Positive Rate Comparison")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fpr_path = os.path.join(plots_dir, "fpr_comparison.png")
    plt.savefig(fpr_path, dpi=150)
    plt.close()
    logger.info("Saved FPR comparison chart -> %s", fpr_path)

    # -- Print summary table ---------------------------------------------------
    print("\n" + "=" * 80)
    print("MODEL COMPARISON REPORT")
    print("=" * 80)
    print(df.to_string())
    print("=" * 80 + "\n")

    return df


# ---------------------------------------------------------------------------
# Save / load metrics
# ---------------------------------------------------------------------------

def save_metrics(metrics: dict, model_name: str, reports_dir: str) -> None:
    """Serialise metrics dict to JSON."""
    os.makedirs(reports_dir, exist_ok=True)
    path = os.path.join(reports_dir, f"{model_name}_metrics.json")
    with open(path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Saved metrics -> %s", path)


def load_all_metrics(reports_dir: str) -> List[dict]:
    """Load all *_metrics.json files from reports_dir."""
    results = []
    for fname in sorted(os.listdir(reports_dir)):
        if fname.endswith("_metrics.json"):
            with open(os.path.join(reports_dir, fname)) as fh:
                results.append(json.load(fh))
    return results
