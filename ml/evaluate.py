"""Unseen-driver evaluation, TTA evaluation, confusion diagnostics, and temperature scaling."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from torch.utils.data import DataLoader

from ml.config import (
    ACTIVITY_MAP,
    ARTIFACTS_DIR,
    CLASS_NAMES,
    EXPERIMENT_LOG_PATH,
    NUM_CLASSES,
    NUM_WORKERS,
    PIN_MEMORY,
    PREFETCH_FACTOR,
    ROOT_DIR,
    USE_BF16,
)
from ml.dataset import (
    DriverBehaviorDataset,
    build_tta_tensors,
    get_val_transforms,
    load_split_dataframes,
    worker_init_fn,
)
from ml.models import VigilDriveNet, count_parameters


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


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 on logits to minimize multi-class NLL."""
    logits_t = torch.from_numpy(logits.astype(np.float64))
    y_t = torch.from_numpy(y_true.astype(np.int64))

    def obj(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        scaled = logits_t / t
        return float(F.cross_entropy(scaled, y_t).item())

    res = minimize(obj, x0=np.array([1.0]), bounds=[(0.2, 5.0)], method="L-BFGS-B")
    return float(res.x[0])


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def extract_top_confusions(cm: np.ndarray, top_k: int = 6) -> list[dict[str, Any]]:
    pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "actual_id": CLASS_NAMES[i],
                        "actual_label": ACTIVITY_MAP[CLASS_NAMES[i]],
                        "predicted_id": CLASS_NAMES[j],
                        "predicted_label": ACTIVITY_MAP[CLASS_NAMES[j]],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_k]


def compute_metrics_bundle(probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    probs_c = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    probs_c /= probs_c.sum(axis=1, keepdims=True)
    y_pred = np.argmax(probs_c, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    nll = float(log_loss(y_true, probs_c, labels=list(range(NUM_CLASSES))))
    ece = compute_ece(probs_c, y_true)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    report = classification_report(
        y_true,
        y_pred,
        target_names=[ACTIVITY_MAP[cid] for cid in CLASS_NAMES],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "log_loss": round(nll, 6),
        "ece": round(ece, 6),
        "confusion_matrix": cm.tolist(),
        "top_confusions": extract_top_confusions(cm),
        "per_class_report": report,
    }


@torch.no_grad()
def predict_logits(
    model: VigilDriveNet,
    val_paths: list[str],
    img_size: int,
    device: torch.device,
    batch_size: int = 32,
    use_tta: bool = False,
) -> tuple[np.ndarray, float]:
    model.eval()
    amp_dtype = torch.bfloat16 if (USE_BF16 and device.type == "cuda") else torch.float32

    if not use_tta:
        ds = DriverBehaviorDataset(val_paths, transform=get_val_transforms(img_size))
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            prefetch_factor=PREFETCH_FACTOR,
            worker_init_fn=worker_init_fn,
        )
        all_logits = []
        # Warmup timing
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(imgs)
            all_logits.append(logits.float().cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.concatenate(all_logits, axis=0), elapsed_ms / len(val_paths)

    # 4-view TTA evaluation
    all_logits = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    chunk = []
    for p in val_paths:
        full_p = ROOT_DIR / p
        bgr = cv2.imread(str(full_p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        chunk.append(build_tta_tensors(rgb, img_size))  # [4, 3, H, W]
        if len(chunk) == max(4, batch_size // 4):
            batch_t = torch.cat(chunk, dim=0).to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(batch_t).float().view(len(chunk), 4, NUM_CLASSES).mean(dim=1)
            all_logits.append(out.cpu().numpy())
            chunk.clear()
    if chunk:
        batch_t = torch.cat(chunk, dim=0).to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model(batch_t).float().view(len(chunk), 4, NUM_CLASSES).mean(dim=1)
        all_logits.append(out.cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.concatenate(all_logits, axis=0), elapsed_ms / len(val_paths)


def evaluate_checkpoint(ckpt_path: Path, update_log: bool = True) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]

    model = VigilDriveNet(
        backbone_name=meta["backbone"],
        num_classes=NUM_CLASSES,
        pretrained=False,
        drop_path_rate=0.0,
        grad_checkpointing=False,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    total_params, _ = count_parameters(model)

    _, val_df, manifest = load_split_dataframes()
    val_paths = val_df["rel_path"].tolist()
    y_true = val_df["label"].to_numpy()

    raw_logits, raw_ms = predict_logits(
        model, val_paths, meta["img_size"], device, batch_size=32, use_tta=False
    )
    tta_logits, tta_ms = predict_logits(
        model, val_paths, meta["img_size"], device, batch_size=24, use_tta=True
    )

    temp_raw = fit_temperature(raw_logits, y_true)
    temp_tta = fit_temperature(tta_logits, y_true)

    raw_metrics = compute_metrics_bundle(softmax_np(raw_logits / temp_raw), y_true)
    tta_metrics = compute_metrics_bundle(softmax_np(tta_logits / temp_tta), y_true)

    # Save logits cache for ensemble optimization
    logits_cache_path = ARTIFACTS_DIR / f"{meta['run_id']}_val_logits.npz"
    np.savez_compressed(
        logits_cache_path,
        raw_logits=raw_logits,
        tta_logits=tta_logits,
        y_true=y_true,
        temp_raw=np.array([temp_raw]),
        temp_tta=np.array([temp_tta]),
    )

    # Update checkpoint metadata with fitted temperatures
    ckpt["meta"]["temperature_raw"] = round(temp_raw, 4)
    ckpt["meta"]["temperature_tta"] = round(temp_tta, 4)
    torch.save(ckpt, ckpt_path)

    entry = {
        "run_id": meta["run_id"],
        "iteration": meta["iteration"],
        "name": meta["name"],
        "backbone": meta["backbone"],
        "input_size": meta["img_size"],
        "channels": 3,
        "params_millions": round(total_params / 1e6, 2),
        "split_protocol": f"Driver-Disjoint Unseen Val (Fold {manifest['val_fold']}, 4 drivers)",
        "unseen_driver_accuracy": tta_metrics["accuracy"],
        "raw_single_view_accuracy": raw_metrics["accuracy"],
        "macro_f1": tta_metrics["macro_f1"],
        "weighted_f1": tta_metrics["weighted_f1"],
        "log_loss": tta_metrics["log_loss"],
        "raw_log_loss": raw_metrics["log_loss"],
        "ece": tta_metrics["ece"],
        "temperature_raw": round(temp_raw, 4),
        "temperature_tta": round(temp_tta, 4),
        "tta_enabled": True,
        "latency_ms_per_image": round(raw_ms, 3),
        "tta_latency_ms_per_image": round(tta_ms, 3),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "confusion_matrix": tta_metrics["confusion_matrix"],
        "top_confusions": tta_metrics["top_confusions"],
        "per_class_report": tta_metrics["per_class_report"],
        "checkpoint": str(ckpt_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "notes": meta.get("notes", ""),
    }

    if update_log:
        log = []
        if EXPERIMENT_LOG_PATH.exists():
            log = json.loads(EXPERIMENT_LOG_PATH.read_text(encoding="utf-8"))
        log = [e for e in log if e.get("run_id") != entry["run_id"]]
        log.append(entry)
        log.sort(key=lambda x: x["iteration"])
        EXPERIMENT_LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")

    print(f"\n=== EVALUATION: {meta['run_id']} ({meta['backbone']} @ {meta['img_size']}px) ===")
    print(f"Raw Single-View Acc : {raw_metrics['accuracy']*100:.2f}% | LogLoss: {raw_metrics['log_loss']:.4f} | {raw_ms:.2f} ms/img")
    print(f"4-View TTA Acc      : {tta_metrics['accuracy']*100:.2f}% | Macro-F1: {tta_metrics['macro_f1']:.4f} | LogLoss: {tta_metrics['log_loss']:.4f} | ECE: {tta_metrics['ece']:.4f}")
    print("Top Confusion Pairs :")
    for c in tta_metrics["top_confusions"][:5]:
        print(f"  {c['actual_id']} ({c['actual_label']}) -> {c['predicted_id']} ({c['predicted_label']}): {c['count']}")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()
    evaluate_checkpoint(Path(args.checkpoint))


if __name__ == "__main__":
    main()
