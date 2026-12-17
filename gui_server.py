"""
gui_server.py
-------------
Flask web server that provides a premium dashboard GUI for the ECG-ResViT
training pipeline.  Exposes REST endpoints for system status, dataset
loading, training control (with SSE streaming), results retrieval, and
single-signal prediction.

Run:
    python gui_server.py            # starts on http://localhost:5000
    python gui_server.py --port 8080
"""

import os
import sys
import json
import time
import queue
import argparse
import threading
import traceback
import numpy as np

from flask import Flask, request, jsonify, send_from_directory, Response

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so we can import project modules
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder="static", static_url_path="/static")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# ---------------------------------------------------------------------------
# Shared training state (protected by a lock)
# ---------------------------------------------------------------------------
_train_lock = threading.Lock()
_train_state = {
    "running": False,
    "cancel_requested": False,
    "thread": None,
}
# Thread-safe queue for SSE events:  each item is a dict that gets JSON-serialised
_event_queue: queue.Queue = queue.Queue()


def _push_event(event_dict: dict):
    """Put an event dict onto the SSE queue."""
    _event_queue.put(event_dict)


# ---------------------------------------------------------------------------
# Routes — Static / index
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ---------------------------------------------------------------------------
# Routes — System status
# ---------------------------------------------------------------------------
@app.route("/api/status")
def api_status():
    gpu_available = False
    try:
        import tensorflow as tf
        gpu_available = bool(tf.config.list_physical_devices("GPU"))
    except Exception:
        pass

    dataset_present = os.path.exists(os.path.join(DATA_DIR, "ECGData.mat"))
    model_saved = os.path.exists(os.path.join(RESULTS_DIR, "best_cnn_vit_model.keras"))
    results_available = os.path.exists(os.path.join(RESULTS_DIR, "training_summary.json"))

    return jsonify({
        "gpu_available": gpu_available,
        "dataset_present": dataset_present,
        "model_saved": model_saved,
        "results_available": results_available,
    })


# ---------------------------------------------------------------------------
# Routes — Dataset
# ---------------------------------------------------------------------------
@app.route("/api/dataset/load", methods=["POST"])
def api_dataset_load():
    try:
        from preprocessing import get_dataset
        X, y = get_dataset(data_dir=DATA_DIR)
        return jsonify({
            "success": True,
            "shape": str(X.shape),
            "counts": str([int((y == i).sum()) for i in range(3)]),
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ---------------------------------------------------------------------------
# Custom Keras callback for streaming epoch metrics via SSE
# ---------------------------------------------------------------------------
class _SSECallback:
    """
    A duck-typed Keras callback that pushes per-epoch metrics onto the
    shared SSE queue and checks the cancel flag.

    We implement it as a plain object with the right method signatures
    so it works with model.fit() callbacks list.
    """

    def __init__(self, total_epochs, epoch_offset=0, phase_label=""):
        self.total_epochs = total_epochs
        self.epoch_offset = epoch_offset
        self.phase_label = phase_label

    # Keras calls set_model / set_params on callbacks
    def set_model(self, model):
        pass

    def set_params(self, params):
        pass

    def on_train_begin(self, logs=None):
        pass

    def on_train_end(self, logs=None):
        pass

    def on_epoch_begin(self, epoch, logs=None):
        if _train_state["cancel_requested"]:
            raise KeyboardInterrupt("Training cancelled by user")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        progress = (epoch + 1) / self.total_epochs if self.total_epochs else 0
        _push_event({
            "type": "epoch",
            "epoch": epoch + 1,
            "epoch_label": f"{self.phase_label} E{epoch + 1}",
            "train_loss": float(logs.get("loss", 0)),
            "val_loss": float(logs.get("val_loss", 0)),
            "train_accuracy": float(logs.get("accuracy", 0)),
            "val_accuracy": float(logs.get("val_accuracy", 0)),
            "progress": progress,
        })

    def on_batch_begin(self, batch, logs=None):
        pass

    def on_batch_end(self, batch, logs=None):
        pass

    def on_test_begin(self, logs=None):
        pass

    def on_test_end(self, logs=None):
        pass

    def on_predict_begin(self, logs=None):
        pass

    def on_predict_end(self, logs=None):
        pass

    def on_train_batch_begin(self, batch, logs=None):
        pass

    def on_train_batch_end(self, batch, logs=None):
        pass

    def on_test_batch_begin(self, batch, logs=None):
        pass

    def on_test_batch_end(self, batch, logs=None):
        pass

    def on_predict_batch_begin(self, batch, logs=None):
        pass

    def on_predict_batch_end(self, batch, logs=None):
        pass


# ---------------------------------------------------------------------------
# Training thread function
# ---------------------------------------------------------------------------
def _training_worker(config: dict):
    """Run the full training pipeline in a background thread."""
    try:
        import tensorflow as tf
        from tensorflow.keras.optimizers import AdamW
        from tensorflow.keras.losses import CategoricalCrossentropy
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
        from tensorflow.keras.utils import to_categorical
        from sklearn.model_selection import StratifiedKFold, train_test_split

        from preprocessing import get_dataset, CLASS_NAMES
        from model import build_cnn_vit_model
        from train import evaluate_fold, specificity_score

        mode = config.get("mode", "quick")
        epochs_override = config.get("epochs")
        batch_size = config.get("batch_size", 16)
        samples_per_class = config.get("samples_per_class", 60)

        if mode == "quick":
            cv_epochs = epochs_override or 2
            tuner_trials = 2
            tuner_epochs = epochs_override or 2
            final_epochs = epochs_override or 2
        elif mode == "full":
            cv_epochs = epochs_override or 50
            tuner_trials = 10
            tuner_epochs = epochs_override or 40
            final_epochs = epochs_override or 40
        else:  # custom
            cv_epochs = epochs_override or 10
            tuner_trials = 3
            tuner_epochs = epochs_override or 10
            final_epochs = epochs_override or 10

        # ---- Load data ----
        _push_event({"type": "log", "message": "Loading dataset...", "level": "log-info"})
        X, y = get_dataset(data_dir=DATA_DIR, samples_per_class=samples_per_class)
        _push_event({"type": "log", "message": f"Dataset: X={X.shape}, y={y.shape}", "level": "log-info"})

        out_dir = RESULTS_DIR
        os.makedirs(out_dir, exist_ok=True)

        # ================================================================
        # Phase 1 — 5-Fold Cross-Validation
        # ================================================================
        _push_event({"type": "phase", "phase": 1, "message": "Phase 1: 5-Fold Cross-Validation"})

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_cat_all = to_categorical(y, num_classes=3)
        fold_metrics = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
            if _train_state["cancel_requested"]:
                _push_event({"type": "cancelled"})
                return

            _push_event({"type": "log", "message": f"Starting fold {fold_idx}/5...", "level": "log-info"})
            tf.keras.backend.clear_session()

            X_train_f, X_val_f = X[train_idx], X[val_idx]
            y_train_f, y_val_f = y_cat_all[train_idx], y_cat_all[val_idx]
            y_val_int = y[val_idx]

            model = build_cnn_vit_model(X.shape[1:], num_classes=3)
            model.compile(
                optimizer=AdamW(learning_rate=3e-4, weight_decay=1e-5, clipnorm=1.0),
                loss=CategoricalCrossentropy(label_smoothing=0.05),
                metrics=["accuracy"],
            )

            sse_cb = _SSECallback(cv_epochs, phase_label=f"CV-F{fold_idx}")
            model.fit(
                X_train_f, y_train_f,
                validation_data=(X_val_f, y_val_f),
                epochs=cv_epochs, batch_size=batch_size, verbose=0,
                callbacks=[
                    sse_cb,
                    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=0, min_lr=1e-6),
                ],
            )

            metrics = evaluate_fold(model, X_val_f, y_val_int, y_val_f, fold_idx, out_dir)
            fold_metrics.append(metrics)
            _push_event({
                "type": "fold_done",
                "fold": fold_idx,
                "accuracy": metrics["accuracy"],
                "loss": metrics["loss"],
            })

        # Average CV metrics
        avg_cv = {}
        for key in ["accuracy", "loss", "precision", "recall", "f1", "roc_auc", "specificity"]:
            avg_cv[f"avg_{key}"] = float(np.mean([m[key] for m in fold_metrics]))

        _push_event({"type": "log", "message": f"CV average accuracy: {avg_cv['avg_accuracy']:.4f}", "level": "log-info"})

        if _train_state["cancel_requested"]:
            _push_event({"type": "cancelled"})
            return

        # ================================================================
        # Phase 2 — Hyperparameter Search
        # ================================================================
        _push_event({"type": "phase", "phase": 2, "message": "Phase 2: Hyperparameter Search"})

        y_cat = to_categorical(y, num_classes=3)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_cat, test_size=0.2, stratify=y, random_state=42
        )

        import keras_tuner as kt

        tf.keras.backend.clear_session()

        def build_hypermodel(hp):
            m = build_cnn_vit_model(
                X_train.shape[1:], num_classes=3,
                dropout=hp.Choice("dropout", [0.1, 0.2, 0.3]),
            )
            m.compile(
                optimizer=AdamW(
                    learning_rate=hp.Choice("learning_rate", [5e-4, 3e-4, 1e-4]),
                    weight_decay=hp.Choice("weight_decay", [1e-4, 1e-5, 1e-6]),
                    clipnorm=1.0,
                ),
                loss=CategoricalCrossentropy(label_smoothing=0.05),
                metrics=["accuracy"],
            )
            return m

        tuner = kt.RandomSearch(
            build_hypermodel,
            objective="val_accuracy",
            max_trials=tuner_trials,
            directory=out_dir,
            project_name="ecg_resvit_tuning",
            overwrite=True,
        )

        sse_cb_tuner = _SSECallback(tuner_epochs, phase_label="Tuner")
        tuner.search(
            X_train, y_train, validation_data=(X_val, y_val),
            epochs=tuner_epochs, batch_size=batch_size,
            callbacks=[
                sse_cb_tuner,
                EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=0, min_lr=1e-6),
            ],
            verbose=0,
        )

        best_hp = tuner.get_best_hyperparameters(1)[0]
        _push_event({"type": "log", "message": f"Best HP: {best_hp.values}", "level": "log-info"})

        if _train_state["cancel_requested"]:
            _push_event({"type": "cancelled"})
            return

        # ================================================================
        # Phase 3 — Final Model
        # ================================================================
        _push_event({"type": "phase", "phase": 3, "message": "Phase 3: Training Final Model"})

        tf.keras.backend.clear_session()

        hp_dict = best_hp.values if hasattr(best_hp, "values") else {}
        dropout_val = hp_dict.get("dropout", 0.2)
        lr_val = hp_dict.get("learning_rate", 3e-4)
        wd_val = hp_dict.get("weight_decay", 1e-5)

        final_model = build_cnn_vit_model(X_train.shape[1:], num_classes=3, dropout=dropout_val)
        final_model.compile(
            optimizer=AdamW(learning_rate=lr_val, weight_decay=wd_val, clipnorm=1.0),
            loss=CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )

        model_save_path = os.path.join(out_dir, "best_cnn_vit_model.keras")
        sse_cb_final = _SSECallback(final_epochs, phase_label="Final")

        final_model.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            epochs=final_epochs, batch_size=batch_size, verbose=0,
            callbacks=[
                sse_cb_final,
                EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=0, min_lr=1e-6),
                ModelCheckpoint(filepath=model_save_path, monitor="val_accuracy",
                                save_best_only=True, verbose=0),
            ],
        )

        # Evaluate final model
        y_val_int = np.argmax(y_val, axis=1)
        final_metrics = evaluate_fold(final_model, X_val, y_val_int, y_val, "final", out_dir)
        final_model.save(model_save_path)

        _push_event({
            "type": "metrics",
            "accuracy": final_metrics["accuracy"],
            "loss": final_metrics["loss"],
            "precision": final_metrics["precision"],
            "recall": final_metrics["recall"],
            "f1": final_metrics["f1"],
            "roc_auc": final_metrics["roc_auc"],
        })

        # ---- Save summary ----
        summary = {
            "fold_metrics": fold_metrics,
            "average_cv": avg_cv,
            "best_hyperparameters": best_hp.values,
            "final_metrics": final_metrics,
        }
        with open(os.path.join(out_dir, "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=4)

        _push_event({"type": "complete"})

    except KeyboardInterrupt:
        _push_event({"type": "cancelled"})
    except Exception as e:
        traceback.print_exc()
        _push_event({"type": "error", "message": str(e)})
    finally:
        with _train_lock:
            _train_state["running"] = False
            _train_state["cancel_requested"] = False


# ---------------------------------------------------------------------------
# Routes — Training control
# ---------------------------------------------------------------------------
@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    with _train_lock:
        if _train_state["running"]:
            return jsonify({"success": False, "error": "Training already in progress"})
        _train_state["running"] = True
        _train_state["cancel_requested"] = False

    # Drain any leftover events
    while not _event_queue.empty():
        try:
            _event_queue.get_nowait()
        except queue.Empty:
            break

    config = request.get_json(force=True, silent=True) or {}
    t = threading.Thread(target=_training_worker, args=(config,), daemon=True)
    _train_state["thread"] = t
    t.start()

    return jsonify({"success": True})


@app.route("/api/train/cancel", methods=["POST"])
def api_train_cancel():
    _train_state["cancel_requested"] = True
    return jsonify({"success": True})


@app.route("/api/train/status")
def api_train_status():
    """Server-Sent Events stream of training progress."""
    def generate():
        while True:
            try:
                event = _event_queue.get(timeout=1.0)
                yield f"data: {json.dumps(event)}\n\n"
                # Terminal events — stop the stream
                if event.get("type") in ("complete", "error", "cancelled"):
                    break
            except queue.Empty:
                # Send keepalive comment to prevent connection timeout
                yield ": keepalive\n\n"
                # If training ended but queue is empty, stop
                if not _train_state["running"]:
                    # Drain remaining
                    while not _event_queue.empty():
                        try:
                            event = _event_queue.get_nowait()
                            yield f"data: {json.dumps(event)}\n\n"
                        except queue.Empty:
                            break
                    break

    return Response(generate(), mimetype="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    })


# ---------------------------------------------------------------------------
# Routes — Results
# ---------------------------------------------------------------------------
@app.route("/api/results")
def api_results():
    summary_path = os.path.join(RESULTS_DIR, "training_summary.json")
    if not os.path.exists(summary_path):
        return jsonify({"error": "No results available"}), 404
    with open(summary_path) as f:
        return jsonify(json.load(f))


@app.route("/api/results/images")
def api_results_images():
    if not os.path.isdir(RESULTS_DIR):
        return jsonify({"images": []})
    images = sorted([
        f for f in os.listdir(RESULTS_DIR)
        if f.endswith(".png")
    ])
    return jsonify({"images": images})


@app.route("/api/results/images/<path:name>")
def api_results_image(name):
    return send_from_directory(RESULTS_DIR, name)


# ---------------------------------------------------------------------------
# Routes — Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        import tensorflow as tf
        from preprocessing import CLASS_NAMES

        model_path = os.path.join(RESULTS_DIR, "best_cnn_vit_model.keras")
        if not os.path.exists(model_path):
            return jsonify({"error": "No trained model found.  Run training first."}), 400

        model = tf.keras.models.load_model(model_path)
        expected_len = model.input_shape[1]  # e.g. 4096

        signal = None
        signal_preview = None

        # --- JSON body with signal array ---
        if request.is_json or (request.content_type and "json" in request.content_type):
            data = request.get_json(force=True)
            signal = np.array(data["signal"], dtype=np.float32)
        else:
            # --- File upload ---
            file = request.files.get("file")
            if file is None:
                return jsonify({"error": "No file or signal provided"}), 400

            filename = file.filename or ""
            if filename.endswith(".mat"):
                import scipy.io as sio
                import tempfile
                tmp = os.path.join(RESULTS_DIR, "_predict_tmp.mat")
                file.save(tmp)
                m = sio.loadmat(tmp, struct_as_record=False, squeeze_me=True)
                # Try common keys
                for key in ["signal", "data", "ecg", "ECGData"]:
                    if key in m:
                        raw = m[key]
                        if hasattr(raw, "Data"):
                            raw = np.asarray(raw.Data, dtype=np.float32)
                        signal = np.asarray(raw, dtype=np.float32).flatten()
                        break
                if signal is None:
                    # Take first non-meta key
                    for key, val in m.items():
                        if not key.startswith("_"):
                            signal = np.asarray(val, dtype=np.float32).flatten()
                            break
                os.remove(tmp)
            elif filename.endswith(".json"):
                raw = json.loads(file.read().decode())
                signal = np.array(raw if isinstance(raw, list) else raw.get("signal", []),
                                  dtype=np.float32)
            else:
                return jsonify({"error": f"Unsupported file type: {filename}"}), 400

        if signal is None or len(signal) == 0:
            return jsonify({"error": "Could not parse signal data"}), 400

        # Trim or pad to expected length
        signal_preview = signal[:min(len(signal), 4096)].tolist()
        if len(signal) > expected_len:
            signal = signal[:expected_len]
        elif len(signal) < expected_len:
            signal = np.pad(signal, (0, expected_len - len(signal)), mode="constant")

        # Z-score normalize
        mu, sigma = signal.mean(), signal.std()
        signal = (signal - mu) / (sigma + 1e-8)

        # Predict
        X_input = signal.reshape(1, expected_len, 1)
        probs = model.predict(X_input, verbose=0)[0]
        pred_idx = int(np.argmax(probs))

        return jsonify({
            "predicted_class": CLASS_NAMES[pred_idx],
            "confidence": float(probs[pred_idx]),
            "probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
            "signal_preview": signal_preview,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECG-ResViT Dashboard Server")
    parser.add_argument("--port", type=int, default=5000, help="Port (default: 5000)")
    parser.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    print(f"\n  ECG-ResViT Dashboard")
    print(f"  Open http://{args.host}:{args.port} in your browser\n")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
