"""
train.py
--------
End-to-end training pipeline for ECG-ResViT:

  1. Load / preprocess the balanced ECG dataset (preprocessing.py)
  2. 5-fold stratified cross-validation of the base model, reporting
     accuracy, loss, precision, recall, F1, ROC AUC, specificity,
     confusion matrix and ROC curve per fold (matches the original
     notebook's step-by-step reporting).
  3. Keras Tuner hyperparameter search (learning rate, weight decay,
     dropout).
  4. Final model trained with the best hyperparameters and evaluated
     on a held-out validation split, then saved.

Run:
    python train.py                     # full run (matches report)
    python train.py --quick             # fast smoke-test (few epochs/trials)
"""

import os
import time
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
# pyrefly: ignore [missing-import]
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve, auc,
)

import keras_tuner as kt

from preprocessing import get_dataset, CLASS_NAMES
from model import build_cnn_vit_model


def specificity_score(y_true, y_pred, num_classes=3):
    """Macro-averaged specificity from a multi-class confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    specs = []
    total = cm.sum()
    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        specs.append(tn / (tn + fp + 1e-8))
    return float(np.mean(specs))


def evaluate_fold(model, X_val, y_val_int, y_val_cat, fold_idx, out_dir, num_classes=3):
    os.makedirs(out_dir, exist_ok=True)
    val_loss, val_accuracy = model.evaluate(X_val, y_val_cat, verbose=0)
    y_pred_probs = model.predict(X_val, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)

    precision = precision_score(y_val_int, y_pred_classes, average="weighted", zero_division=0)
    recall = recall_score(y_val_int, y_pred_classes, average="weighted", zero_division=0)
    f1 = f1_score(y_val_int, y_pred_classes, average="weighted", zero_division=0)
    
    try:
        roc_auc_val = float(roc_auc_score(y_val_cat, y_pred_probs, multi_class="ovr"))
    except Exception:
        roc_auc_val = 0.0

    specificity = specificity_score(y_val_int, y_pred_classes, num_classes)

    print(f"\nFold {fold_idx}:")
    print(f"Validation Accuracy = {val_accuracy:.4f}")
    print(f"Validation Loss = {val_loss:.4f}")
    print(f"Precision = {precision:.4f}")
    print(f"Recall (Sensitivity) = {recall:.4f}")
    print(f"F1 Score = {f1:.4f}")
    print(f"ROC AUC = {roc_auc_val:.4f}")
    print(f"Specificity = {specificity:.4f}")
    print(f"Classification Report for Fold {fold_idx}:\n",
          classification_report(y_val_int, y_pred_classes, target_names=CLASS_NAMES, zero_division=0))

    # Confusion Matrix Plot
    cm = confusion_matrix(y_val_int, y_pred_classes)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix for Fold {fold_idx}")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, f"fold{fold_idx}_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # ROC Curve Plot
    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_val_cat[:, i], y_pred_probs[:, i])
        plt.plot(fpr, tpr, label=f"Class {i} ({CLASS_NAMES[i]}) (AUC = {auc(fpr, tpr):.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve for Fold {fold_idx}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(out_dir, f"fold{fold_idx}_roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()

    return {
        "accuracy": float(val_accuracy),
        "loss": float(val_loss),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_val),
        "specificity": float(specificity),
    }


def run_cross_validation(X, y, epochs, batch_size=16, out_dir="results", n_splits=5):
    os.makedirs(out_dir, exist_ok=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_cat_all = to_categorical(y, num_classes=3)
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        tf.keras.backend.clear_session()
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y_cat_all[train_idx], y_cat_all[val_idx]
        y_val_int = y[val_idx]

        model = build_cnn_vit_model(X.shape[1:], num_classes=3)
        model.compile(
            optimizer=AdamW(learning_rate=3e-4, weight_decay=1e-5, clipnorm=1.0),
            loss=CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )

        start = time.time()
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs, batch_size=batch_size, verbose=2,
            callbacks=[
                EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6),
            ],
        )
        exec_time = time.time() - start

        metrics = evaluate_fold(model, X_val, y_val_int, y_val, fold_idx, out_dir)
        metrics["execution_time"] = float(exec_time)
        print(f"Execution Time = {exec_time:.2f} seconds")
        fold_metrics.append(metrics)

    print("\nAverage Cross-Validation Metrics:")
    avg_metrics = {}
    for key in ["accuracy", "loss", "precision", "recall", "f1", "roc_auc", "specificity", "execution_time"]:
        avg = float(np.mean([m[key] for m in fold_metrics]))
        avg_metrics[f"avg_{key}"] = avg
        print(f"{key}: {avg:.4f}")

    return fold_metrics, avg_metrics


def run_hyperparameter_search(X_train, y_train, X_val, y_val, out_dir="results",
                                max_trials=10, epochs=25, batch_size=16):
    os.makedirs(out_dir, exist_ok=True)
    tf.keras.backend.clear_session()

    def build_hypermodel(hp):
        model = build_cnn_vit_model(
            X_train.shape[1:], num_classes=3,
            dropout=hp.Choice("dropout", [0.1, 0.2, 0.3]),
        )
        model.compile(
            optimizer=AdamW(
                learning_rate=hp.Choice("learning_rate", [5e-4, 3e-4, 1e-4]),
                weight_decay=hp.Choice("weight_decay", [1e-4, 1e-5, 1e-6]),
                clipnorm=1.0,
            ),
            loss=CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )
        return model

    tuner = kt.RandomSearch(
        build_hypermodel,
        objective="val_accuracy",
        max_trials=max_trials,
        directory=out_dir,
        project_name="ecg_resvit_tuning",
        overwrite=True,
    )

    tuner.search(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6),
        ],
        verbose=2,
    )

    best_hp = tuner.get_best_hyperparameters(1)[0]
    print("\nBest hyperparameters found:")
    for k, v in best_hp.values.items():
        print(f"  {k}: {v}")
    return best_hp


def train_final_model(X_train, y_train, X_val, y_val, best_hp, out_dir="results", epochs=40, batch_size=16):
    os.makedirs(out_dir, exist_ok=True)
    tf.keras.backend.clear_session()

    hp_dict = best_hp.values if hasattr(best_hp, "values") else {}
    dropout_val = hp_dict.get("dropout", 0.2)
    lr_val = hp_dict.get("learning_rate", 3e-4)
    wd_val = hp_dict.get("weight_decay", 1e-5)

    model = build_cnn_vit_model(X_train.shape[1:], num_classes=3, dropout=dropout_val)
    model.compile(
        optimizer=AdamW(learning_rate=lr_val, weight_decay=wd_val, clipnorm=1.0),
        loss=CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    model_save_path = os.path.join(out_dir, "best_cnn_vit_model.keras")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6),
        ModelCheckpoint(filepath=model_save_path, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size, verbose=2,
        callbacks=callbacks,
    )

    y_val_int = np.argmax(y_val, axis=1)
    metrics = evaluate_fold(model, X_val, y_val_int, y_val, "final", out_dir)
    print("\nFinal model metrics:", metrics)

    # Ensure model is saved with best restored weights
    model.save(model_save_path)
    print(f"Saved final model to {model_save_path}")
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description="ECG-ResViT Training Pipeline")
    parser.add_argument("--quick", action="store_true",
                        help="Fast smoke test: fewer epochs/trials/samples")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Training batch size (default: 16)")
    parser.add_argument("--samples-per-class", type=int, default=None,
                        help="Number of samples per class (default: 300 full, 60 quick)")
    args = parser.parse_args()

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    if args.quick:
        samples_per_class = args.samples_per_class or 60
        cv_epochs = args.epochs or 2
        tuner_trials = 2
        tuner_epochs = args.epochs or 2
        final_epochs = args.epochs or 2
    else:
        samples_per_class = args.samples_per_class or 300
        cv_epochs = args.epochs or 50
        tuner_trials = 10
        tuner_epochs = args.epochs or 40
        final_epochs = args.epochs or 40

    X, y = get_dataset(samples_per_class=samples_per_class)

    print("\n===== Step 1: 5-Fold Cross-Validation =====")
    fold_metrics, avg_cv = run_cross_validation(
        X, y, epochs=cv_epochs, batch_size=args.batch_size, out_dir=out_dir
    )

    print("\n===== Step 2: Keras Tuner Hyperparameter Search =====")
    y_cat = to_categorical(y, num_classes=3)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.2, stratify=y, random_state=42
    )
    best_hp = run_hyperparameter_search(
        X_train, y_train, X_val, y_val, out_dir=out_dir,
        max_trials=tuner_trials, epochs=tuner_epochs, batch_size=args.batch_size
    )

    print("\n===== Step 3: Train Final Model =====")
    final_model, final_metrics = train_final_model(
        X_train, y_train, X_val, y_val, best_hp,
        out_dir=out_dir, epochs=final_epochs, batch_size=args.batch_size
    )

    # Save summary report JSON
    summary_report = {
        "fold_metrics": fold_metrics,
        "average_cv": avg_cv,
        "best_hyperparameters": best_hp.values,
        "final_metrics": final_metrics,
    }
    summary_path = os.path.join(out_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_report, f, indent=4)
    print(f"\nTraining summary report saved to {summary_path}")


if __name__ == "__main__":
    main()

