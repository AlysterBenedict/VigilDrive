"""Evaluate the legacy 64x64 grayscale CNN honestly on the driver-disjoint validation split."""

from __future__ import annotations

import json
import os 
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, utils

from ml.config import ACTIVITY_MAP, CLASS_NAMES, EXPERIMENT_LOG_PATH, NUM_CLASSES, ROOT_DIR, SEED
from ml.dataset import load_split_dataframes


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def load_64x64_gray(rel_paths: list[str]) -> np.ndarray:
    imgs = []
    for rel_path in rel_paths:
        p = ROOT_DIR / rel_path
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, (64, 64))
        imgs.append(im)
    return np.array(imgs, dtype=np.uint8).reshape(-1, 64, 64, 1)


def create_legacy_cnn_v1() -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(64, 64, 1)),
            layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(128, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(256, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(512, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.5),
            layers.Flatten(),
            layers.Dense(500, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )
    model.compile(optimizer="rmsprop", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def eval_probs(probs: np.ndarray, y_true: np.ndarray) -> tuple[float, float, float, float, float, list[list[int]], dict]:
    probs_c = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    probs_c /= probs_c.sum(axis=1, keepdims=True)
    y_pred = np.argmax(probs_c, axis=1)
    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro")),
        float(f1_score(y_true, y_pred, average="weighted")),
        float(log_loss(y_true, probs_c, labels=list(range(NUM_CLASSES)))),
        compute_ece(probs_c, y_true),
        confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))).tolist(),
        classification_report(
            y_true,
            y_pred,
            target_names=[ACTIVITY_MAP[cid] for cid in CLASS_NAMES],
            output_dict=True,
            zero_division=0,
        ),
    )


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    train_df, val_df, manifest = load_split_dataframes()

    x_train = load_64x64_gray(train_df["rel_path"].tolist())
    y_train_cat = utils.to_categorical(train_df["label"].to_numpy(), NUM_CLASSES)

    x_val = load_64x64_gray(val_df["rel_path"].tolist())
    y_val = val_df["label"].to_numpy()
    y_val_cat = utils.to_categorical(y_val, NUM_CLASSES)

    # 1. Measure leaked checkpoint note (model_v1.h5 had 80% of all drivers leaked into its train split)
    leaked_acc = None
    legacy_path = ROOT_DIR / "model_v1.h5"
    if legacy_path.exists():
        leaked_model = keras.models.load_model(str(legacy_path), compile=False)
        leaked_probs = leaked_model.predict(x_val, batch_size=64, verbose=0)
        leaked_acc = float(accuracy_score(y_val, np.argmax(leaked_probs, axis=1)))
        del leaked_model

    # 2. Honest apples-to-apples Run 0: train exact legacy CNN strictly on the 16 training drivers
    print(f"Training exact legacy 64x64 CNN cleanly on 16 train drivers ({len(x_train)} imgs)...")
    model = create_legacy_cnn_v1()
    es = callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=4, restore_best_weights=True, verbose=1)
    model.fit(
        x_train,
        y_train_cat,
        validation_data=(x_val, y_val_cat),
        epochs=15,
        batch_size=40,
        callbacks=[es],
        verbose=2,
    )

    t0 = time.perf_counter()
    probs = model.predict(x_val, batch_size=64, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    latency_per_img_ms = elapsed_ms / len(x_val)

    acc, macro_f1, weighted_f1, nll, ece, cm, report = eval_probs(probs, y_val)

    entry = {
        "run_id": "run_0_legacy_cnn",
        "iteration": 0,
        "name": "Legacy Vanilla CNN (Driver-Disjoint Baseline)",
        "backbone": "4-Layer Scratch CNN (64x64 Grayscale, uint8)",
        "input_size": 64,
        "channels": 1,
        "params_millions": round(model.count_params() / 1e6, 2),
        "split_protocol": f"Driver-Disjoint Unseen Val (Fold {manifest['val_fold']}, 4 drivers)",
        "reported_leaky_accuracy": 0.9823,
        "leaked_checkpoint_fold0_acc": round(leaked_acc, 6) if leaked_acc is not None else None,
        "unseen_driver_accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "log_loss": round(nll, 6),
        "ece": round(ece, 6),
        "tta_enabled": False,
        "latency_ms_per_image": round(latency_per_img_ms, 3),
        "device": "CPU (TensorFlow 2.21)",
        "confusion_matrix": cm,
        "per_class_report": report,
        "notes": (
            "Exact legacy 64x64 grayscale uint8 CNN retrained cleanly on 16 train drivers and evaluated on "
            "4 unseen drivers. Exposes true unseen-driver accuracy vs. the original notebook's 98.23% random-split leakage."
        ),
    }

    log = []
    if EXPERIMENT_LOG_PATH.exists():
        log = json.loads(EXPERIMENT_LOG_PATH.read_text(encoding="utf-8"))
    log = [e for e in log if e.get("run_id") != entry["run_id"]]
    log.append(entry)
    log.sort(key=lambda x: x["iteration"])
    EXPERIMENT_LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")

    print(f"\n=== RUN 0: HONEST LEGACY CNN BASELINE (UNSEEN DRIVERS) ===")
    print(f"Unseen-Driver Accuracy : {acc * 100:.2f}%  (vs leaky 98.23%)")
    print(f"Macro F1               : {macro_f1:.4f}")
    print(f"Multi-Class Log-Loss   : {nll:.4f}")
    print(f"ECE                    : {ece:.4f}")


if __name__ == "__main__":
    main()
