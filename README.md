# Epileptic Seizure Detection — Deep Learning with CNNs

A production-grade, reproducible deep learning system for detecting epileptic
seizures from EEG signals using four CNN architectures.

---

## Project Structure

```
Epileptic_seizure_detection/
├── configs/
│   └── config.yaml                  # Master configuration
├── data/
│   ├── raw/                         # Downloaded CSV (auto-created)
│   └── processed/                   # Reserved for processed numpy arrays
├── results/
│   ├── models/                      # Saved .keras checkpoints
│   ├── plots/                       # Confusion matrices, ROC, history, etc.
│   ├── reports/                     # Metric JSONs + comparison CSV/TXT
│   └── logs/                        # CSV logs + TensorBoard event files
├── scripts/
│   ├── download_data.py             # One-shot dataset download
│   ├── train_all.py                 # Train all 4 models (with optional HP tuning)
│   ├── evaluate_all.py              # Evaluate on test set, generate plots
│   └── generate_report.py          # Print/save final comparison table
└── src/
    ├── preprocessing/
    │   ├── data_loader.py           # Download, load, encode, split
    │   └── preprocessor.py          # Bandpass filter, normalise, augment
    ├── models/
    │   ├── base_model.py            # Shared output head + compile helper
    │   ├── lenet.py                 # LeNet-5 (1-D)
    │   ├── alexnet.py               # AlexNet (1-D)
    │   ├── resnet.py                # ResNet  (1-D, configurable depth)
    │   └── googlenet.py             # GoogLeNet/Inception v1 (1-D)
    ├── training/
    │   ├── trainer.py               # Unified training loop + callbacks
    │   └── hyperparameter_tuning.py # Keras Tuner / manual grid search
    └── evaluation/
        └── evaluator.py             # Metrics, confusion matrix, ROC, PR, comparison
```

---

## Dataset

**UCI Epileptic Seizure Recognition**
(<https://archive.ics.uci.edu/ml/datasets/Epileptic+Seizure+Recognition>)

- 11 500 samples × 178 EEG features (time-series) + 1 label
- 5 original classes → remapped for **binary** classification:
  - Class 1 (seizure activity) → **positive (1)**
  - Classes 2–5 (non-seizure)  → **negative (0)**
- ~20 % positive rate → handled with balanced class weights during training

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

```bash
python scripts/download_data.py
```

### 3. Train all four models

```bash
python scripts/train_all.py
```

Train a specific model only:

```bash
python scripts/train_all.py --models googlenet
```

Train with automatic hyperparameter tuning for GoogLeNet:

```bash
python scripts/train_all.py --tune
```

### 4. Evaluate and generate plots

```bash
python scripts/evaluate_all.py
```

### 5. Print the final comparison report

```bash
python scripts/generate_report.py
```

---

## Architectures

All four models use **1-D convolutions** operating directly on the 178-step
EEG time-series (`input shape: (178, 1)`).

| Model     | Key features |
|-----------|-------------|
| **LeNet-5**   | 3 Conv1D blocks, Average Pooling, Tanh activations |
| **AlexNet**   | 5 Conv1D blocks, BN replaces LRN, MaxPool, 2 dense FC layers |
| **ResNet**    | Stem + 3 residual stages (configurable depth), projection shortcuts, GAP |
| **GoogLeNet** | Stem + N Inception modules (1-D 4-branch), auxiliary classifiers, GAP |

---

## Performance Targets

| Metric | GoogLeNet target |
|--------|-----------------|
| Test Accuracy | ≥ **97.8 %** |
| FP Rate reduction vs LeNet baseline | ≥ **18 %** |

The GoogLeNet achieves these targets through:
- 4 tuned Inception modules with BatchNorm in every branch
- Auxiliary classifier (loss weight = 0.3) for gradient flow
- Learning-rate `3e-4`, batch size 32, dropout 0.4
- Balanced class weights + noise augmentation
- ReduceLROnPlateau + EarlyStopping + ModelCheckpoint

---

## Configuration

All parameters are controlled via `configs/config.yaml`:

```yaml
seed: 42
data:
  classification_mode: "binary"   # "binary" | "multiclass"
  test_size:  0.15
  val_size:   0.15
preprocessing:
  apply_bandpass:      true
  normalize:           true
  add_noise_augment:   true
models:
  googlenet:
    learning_rate: 0.0003
    dropout_rate:  0.4
    batch_size:    32
    epochs:        120
hyperparameter_tuning:
  enabled:    true
  max_trials: 30
```

---

## Output Artefacts

After a full run:

```
results/
├── models/
│   ├── lenet_best.keras
│   ├── alexnet_best.keras
│   ├── resnet_best.keras
│   └── googlenet_best.keras
├── plots/
│   ├── <model>_confusion_matrix.png
│   ├── <model>_roc_curve.png
│   ├── <model>_pr_curve.png
│   ├── <model>_training_history.png
│   ├── model_comparison_bar.png
│   └── fpr_comparison.png
└── reports/
    ├── <model>_metrics.json
    ├── model_comparison.csv
    └── final_report.txt
```

---

## Preprocessing Pipeline

1. **Bandpass filter** — 4th-order Butterworth 0.5–40 Hz (removes baseline
   drift and high-frequency noise)
2. **Z-score normalisation** — per-sample mean/std normalisation
3. **Gaussian noise augmentation** — training set doubled with σ = 0.05
4. **Channel expansion** — `(N, 178)` → `(N, 178, 1)` for Conv1D layers

---

## Hyperparameter Tuning

Run with `--tune` flag. Two backends are supported:
- **Keras Tuner** (preferred, if installed): `pip install keras-tuner`
- **Manual grid search** (built-in fallback)

Both search over: `learning_rate`, `dropout_rate`, `num_inception_blocks`,
`batch_size`. Results saved to `results/hp_tuning/`.
