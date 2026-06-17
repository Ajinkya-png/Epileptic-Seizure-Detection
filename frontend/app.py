

import os
import sys
import json
import glob
import logging
import threading
import subprocess
import time
import numpy as np

from flask import (
    Flask, render_template, request, jsonify,
    send_from_directory, abort, Response, stream_with_context
)

# ── Path setup: allow imports from project root ───────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.preprocessing.preprocessor import (
    apply_bandpass_filter, normalize_per_sample, expand_channel_dim
)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "eeg-seizure-detection-2024"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Training state (shared across requests) ───────────────────────────────────
_train_lock  = threading.Lock()
_train_log   = []          # list of strings, grows during training
_train_state = {
    "running":  False,
    "proc":     None,
    "models":   [],
    "exit_code": None,
}


def _reader_thread(proc):
    """Background thread: reads subprocess stdout line-by-line into _train_log."""
    global _train_log, _train_state
    for raw in iter(proc.stdout.readline, ""):
        line = raw.rstrip("\r\n")
        _train_log.append(line)
    proc.wait()
    _train_state["running"]   = False
    _train_state["exit_code"] = proc.returncode


# ── Constants ─────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = os.path.join(ROOT, "results", "models")
REPORTS_DIR    = os.path.join(ROOT, "results", "reports")
PLOTS_DIR      = os.path.join(ROOT, "results", "plots")
DATA_PATH      = os.path.join(ROOT, "data", "raw", "data.csv")

MODELS = ["lenet", "alexnet", "resnet", "googlenet"]
PREPROCESS_CFG = {
    "apply_bandpass": True,
    "bandpass_low": 0.5,
    "bandpass_high": 40.0,
    "sample_rate": 173.61,
}

# ── Model cache (lazy-loaded) ─────────────────────────────────────────────────
_model_cache: dict = {}


def load_model(name: str):
    """Load a Keras checkpoint, caching it for reuse."""
    if name in _model_cache:
        return _model_cache[name]

    import tensorflow as tf
    path = os.path.join(CHECKPOINT_DIR, f"{name}_best.keras")
    if not os.path.exists(path):
        return None
    try:
        model = tf.keras.models.load_model(path)
        _model_cache[name] = model
        logger.info("Loaded model: %s", name)
        return model
    except Exception as exc:
        logger.warning("Could not load %s: %s", name, exc)
        return None


# ── Dataset sampling ──────────────────────────────────────────────────────────

def get_random_sample(label_filter: str = "any"):
    """Return a random EEG row from data.csv as a list of 178 floats."""
    import pandas as pd
    if not os.path.exists(DATA_PATH):
        return None, None

    df = pd.read_csv(DATA_PATH)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Rename feature cols
    feature_cols = [c for c in df.columns if c not in ("y",)]
    rename_map = {col: f"X{i+1}" for i, col in enumerate(feature_cols)}
    rename_map["y"] = "y"
    df = df.rename(columns=rename_map)

    if label_filter == "seizure":
        df = df[df["y"] == 1]
    elif label_filter == "normal":
        df = df[df["y"] != 1]

    row = df.sample(1).iloc[0]
    values = row[[f"X{i}" for i in range(1, 179)]].tolist()
    true_label = int(row["y"] == 1)
    return values, true_label


def preprocess_sample(values: list) -> np.ndarray:
    """Apply bandpass + z-score + channel expand to a single sample."""
    x = np.array(values, dtype=np.float32).reshape(1, 178)
    x = apply_bandpass_filter(x, PREPROCESS_CFG)
    x = normalize_per_sample(x)
    x = expand_channel_dim(x)
    return x


# ── Page routes ───────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    status = _build_status()
    metrics = _load_all_metrics()
    dataset_info = _dataset_info()
    return render_template("dashboard.html",
                           status=status,
                           metrics=metrics,
                           dataset_info=dataset_info)


@app.route("/predict")
def predict_page():
    status = _build_status()
    trained = [m for m, s in status.items() if s["trained"]]
    return render_template("predict.html", trained_models=trained, status=status)


@app.route("/models")
def models_page():
    metrics = _load_all_metrics()
    status = _build_status()
    arch_info = _architecture_info()
    return render_template("models.html",
                           metrics=metrics,
                           status=status,
                           arch_info=arch_info)


@app.route("/visualizations")
def visualizations_page():
    plots  = _list_plots()
    status = _build_status()
    return render_template("visualizations.html", plots=plots, status=status)


# ── API routes ────────────────────────────────────────────────────────────────

@app.route("/api/status")
def api_status():
    return jsonify(_build_status())


@app.route("/api/metrics")
def api_metrics():
    return jsonify(_load_all_metrics())


@app.route("/api/sample")
def api_sample():
    label_filter = request.args.get("filter", "any")
    values, true_label = get_random_sample(label_filter)
    if values is None:
        return jsonify({"error": "Dataset not found"}), 404
    return jsonify({"values": values, "true_label": true_label})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    model_name = data.get("model", "lenet")
    values     = data.get("values", [])

    if len(values) != 178:
        return jsonify({"error": f"Expected 178 values, got {len(values)}"}), 400

    model = load_model(model_name)
    if model is None:
        return jsonify({"error": f"Model '{model_name}' not trained yet"}), 404

    try:
        x = preprocess_sample(values)
        raw = model.predict(x, verbose=0)

        # Handle multi-output (GoogLeNet)
        if isinstance(raw, dict):
            raw = raw["output"]
        elif isinstance(raw, (list, tuple)):
            raw = raw[0]

        prob = float(np.squeeze(raw))
        label = int(prob >= 0.5)

        return jsonify({
            "model":       model_name,
            "probability": round(prob, 4),
            "label":       label,
            "label_name":  "Seizure" if label == 1 else "Non-Seizure",
            "confidence":  round(max(prob, 1 - prob) * 100, 1),
        })
    except Exception as exc:
        logger.exception("Prediction error")
        return jsonify({"error": str(exc)}), 500


@app.route("/api/train", methods=["POST"])
def api_train_start():
    """Start a training subprocess for the requested models."""
    global _train_log, _train_state

    with _train_lock:
        if _train_state["running"]:
            return jsonify({"error": "Training is already running"}), 409

        data   = request.get_json(force=True) or {}
        models = data.get("models", [])
        tune   = bool(data.get("tune", False))

        if not models:
            return jsonify({"error": "No models selected"}), 400

        valid = [m for m in models if m in MODELS]
        if not valid:
            return jsonify({"error": "Invalid model names"}), 400

        cmd = [
            sys.executable, "-u",
            os.path.join(ROOT, "scripts", "train_all.py"),
            "--models"
        ] + valid
        if tune:
            cmd.append("--tune")

        env = {**os.environ, "PYTHONUNBUFFERED": "1"}

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                bufsize=1,
                universal_newlines=True,
                env=env,
            )
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        _train_log = []
        _train_state.update({
            "running":   True,
            "proc":      proc,
            "models":    valid,
            "exit_code": None,
        })

        t = threading.Thread(target=_reader_thread, args=(proc,), daemon=True)
        t.start()

    logger.info("Training started: models=%s tune=%s", valid, tune)
    return jsonify({"status": "started", "models": valid})


@app.route("/api/train/stream")
def api_train_stream():
    """SSE endpoint — streams training log lines to the browser."""
    def generate():
        idx = 0
        while True:
            log_now = _train_log
            # Resync if idx somehow fell behind (e.g. list was replaced)
            if idx > len(log_now):
                idx = len(log_now)
            while idx < len(log_now):
                line = log_now[idx].replace("\n", " ").replace("\r", "")
                yield f"data: {line}\n\n"
                idx += 1

            if not _train_state["running"] and idx >= len(_train_log):
                code = _train_state.get("exit_code", 0)
                yield f"data: __DONE__{code}\n\n"
                break

            time.sleep(0.15)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":       "keep-alive",
        },
    )


@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    """Terminate the running training process."""
    with _train_lock:
        proc = _train_state.get("proc")
        if proc and _train_state["running"]:
            proc.terminate()
            _train_state["running"] = False
            logger.info("Training process terminated by user")
            return jsonify({"status": "stopped"})
    return jsonify({"status": "not_running"})


@app.route("/api/train/running")
def api_train_running():
    """Quick poll: is a training process currently active?"""
    return jsonify({
        "running":   _train_state["running"],
        "models":    _train_state["models"],
        "exit_code": _train_state["exit_code"],
        "log_lines": len(_train_log),
    })


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate_start():
    """Start evaluate_all.py as a subprocess, streamed like training."""
    global _train_log, _train_state

    with _train_lock:
        if _train_state["running"]:
            return jsonify({"error": "A process is already running"}), 409

        cmd = [
            sys.executable, "-u",
            os.path.join(ROOT, "scripts", "evaluate_all.py"),
        ]
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                bufsize=1,
                universal_newlines=True,
                env=env,
            )
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        _train_log = []
        _train_state.update({
            "running":   True,
            "proc":      proc,
            "models":    ["evaluation"],
            "exit_code": None,
        })
        t = threading.Thread(target=_reader_thread, args=(proc,), daemon=True)
        t.start()

    return jsonify({"status": "started"})


@app.route("/api/evaluate/stream")
def api_evaluate_stream():
    """Reuse the same SSE generator as training."""
    return api_train_stream()


@app.route("/plots/<path:filename>")
def serve_plot(filename):
    if not os.path.exists(PLOTS_DIR):
        abort(404)
    return send_from_directory(PLOTS_DIR, filename)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_status() -> dict:
    result = {}
    for name in MODELS:
        ckpt = os.path.join(CHECKPOINT_DIR, f"{name}_best.keras")
        exists = os.path.exists(ckpt)
        mtime  = None
        if exists:
            import datetime
            mtime = datetime.datetime.fromtimestamp(
                os.path.getmtime(ckpt)
            ).strftime("%b %d, %Y  %H:%M")
        result[name] = {"trained": exists, "checkpoint": ckpt, "saved_at": mtime}
    return result


def _load_all_metrics() -> list:
    if not os.path.exists(REPORTS_DIR):
        return []
    results = []
    for fname in sorted(os.listdir(REPORTS_DIR)):
        if fname.endswith("_metrics.json"):
            try:
                with open(os.path.join(REPORTS_DIR, fname)) as fh:
                    results.append(json.load(fh))
            except Exception:
                pass
    return results


def _dataset_info() -> dict:
    if not os.path.exists(DATA_PATH):
        return {}
    import pandas as pd
    df = pd.read_csv(DATA_PATH)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    total     = len(df)
    seizure   = int((df["y"] == 1).sum())
    nonseizure = total - seizure
    return {
        "total":      total,
        "seizure":    seizure,
        "nonseizure": nonseizure,
        "seizure_pct": round(seizure / total * 100, 1),
        "features":   178,
    }


def _architecture_info() -> dict:
    return {
        "lenet": {
            "full_name":   "LeNet-5 (1-D)",
            "year":        1998,
            "params":      "~52 K",
            "depth":       "5 layers",
            "key_feature": "AvgPool1D, Tanh activations",
            "description": "Classic architecture adapted from LeCun's original. Simple and fast."
        },
        "alexnet": {
            "full_name":   "AlexNet (1-D)",
            "year":        2012,
            "params":      "~4.8 M",
            "depth":       "8 layers",
            "key_feature": "BatchNorm, MaxPool1D, 2x FC heads",
            "description": "Deeper network with batch normalisation replacing LRN."
        },
        "resnet": {
            "full_name":   "ResNet (1-D)",
            "year":        2015,
            "params":      "~690 K",
            "depth":       "20+ layers",
            "key_feature": "Residual skip connections, GAP",
            "description": "Skip connections prevent vanishing gradients in deeper networks."
        },
        "googlenet": {
            "full_name":   "GoogLeNet / Inception v1 (1-D)",
            "year":        2014,
            "params":      "~3.1 M",
            "depth":       "22 layers",
            "key_feature": "4-branch Inception modules, Aux classifiers",
            "description": "Parallel convolution branches capture multi-scale temporal features."
        },
    }


def _list_plots() -> dict:
    if not os.path.exists(PLOTS_DIR):
        return {}
    plots = {}
    for name in MODELS:
        plots[name] = {}
        for plot_type in ["confusion_matrix", "roc_curve", "pr_curve", "training_history"]:
            fname = f"{name}_{plot_type}.png"
            if os.path.exists(os.path.join(PLOTS_DIR, fname)):
                plots[name][plot_type] = fname
    # Global comparison plots
    plots["comparison"] = {}
    for fname in ["model_comparison_bar.png", "fpr_comparison.png"]:
        if os.path.exists(os.path.join(PLOTS_DIR, fname)):
            plots["comparison"][fname.replace(".png", "")] = fname
    return plots


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.chdir(ROOT)   # ensure relative paths work
    print("\n  Epileptic Seizure Detection  |  Dashboard")
    print("  http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
