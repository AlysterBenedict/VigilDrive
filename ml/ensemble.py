"""Multi-family calibrated ensemble optimizer, champion metrics exporter, and pseudo-label generator."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import torch
from scipy.optimize import minimize

from ml.config import (
    ARTIFACTS_DIR,
    ENSEMBLE_CONFIG_PATH,
    EXPERIMENT_LOG_PATH,
    METRICS_PATH,
    NUM_CLASSES,
    ROOT_DIR,
    TEST_IMGS_DIR,
    USE_BF16,
)
from ml.dataset import build_tta_tensors, load_split_dataframes
from ml.evaluate import compute_metrics_bundle, fit_temperature, softmax_np
from ml.models import VigilDriveNet


def build_ensemble(
    run_ids: list[str],
    ensemble_run_id: str = "run_champion_ensemble",
    ensemble_name: str = "VigilDrive Calibrated Multi-Family Ensemble",
    iteration: int = 99,
) -> dict[str, Any]:
    """Optimize convex blend of temperature-scaled TTA probabilities across diverse model families."""
    log = json.loads(EXPERIMENT_LOG_PATH.read_text(encoding="utf-8"))
    by_id = {e["run_id"]: e for e in log}

    calibrated_probs_tta: list[np.ndarray] = []
    calibrated_probs_raw: list[np.ndarray] = []
    member_specs: list[dict[str, Any]] = []
    y_true_ref: np.ndarray | None = None

    for rid in run_ids:
        npz_path = ARTIFACTS_DIR / f"{rid}_val_logits.npz"
        data = np.load(npz_path)
        y_true = data["y_true"]
        if y_true_ref is None:
            y_true_ref = y_true
        else:
            assert np.array_equal(y_true_ref, y_true), f"Validation set mismatch for {rid}"

        t_tta = float(data["temp_tta"][0])
        t_raw = float(data["temp_raw"][0])
        calibrated_probs_tta.append(softmax_np(data["tta_logits"] / t_tta))
        calibrated_probs_raw.append(softmax_np(data["raw_logits"] / t_raw))

        entry = by_id[rid]
        member_specs.append(
            {
                "run_id": rid,
                "name": entry["name"],
                "backbone": entry["backbone"],
                "img_size": entry["input_size"],
                "checkpoint": entry["checkpoint"],
                "temperature_raw": entry["temperature_raw"],
                "temperature_tta": entry["temperature_tta"],
                "individual_tta_accuracy": entry["unseen_driver_accuracy"],
                "individual_log_loss": entry["log_loss"],
                "params_millions": entry["params_millions"],
            }
        )

    assert y_true_ref is not None

    # Optimize convex blend weights on TTA calibrated probabilities to minimize NLL
    k = len(run_ids)

    def nll_loss(weights: np.ndarray) -> float:
        w = weights / np.sum(weights)
        blend = sum(wi * pi for wi, pi in zip(w, calibrated_probs_tta))
        blend = np.clip(blend, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(np.log(blend[np.arange(len(y_true_ref)), y_true_ref])))

    init_w = np.ones(k) / k
    bounds = [(0.05, 1.0) for _ in range(k)]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(nll_loss, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    opt_w = (res.x / np.sum(res.x)).tolist()

    # Compare uniform blend vs NLL-optimized blend on accuracy & log_loss
    uniform_blend = sum((1.0 / k) * p for p in calibrated_probs_tta)
    opt_blend = sum(wi * p for wi, p in zip(opt_w, calibrated_probs_tta))

    u_metrics = compute_metrics_bundle(uniform_blend, y_true_ref)
    o_metrics = compute_metrics_bundle(opt_blend, y_true_ref)

    if (o_metrics["accuracy"] > u_metrics["accuracy"]) or (
        o_metrics["accuracy"] == u_metrics["accuracy"] and o_metrics["log_loss"] <= u_metrics["log_loss"]
    ):
        final_w = [round(float(x), 4) for x in opt_w]
        final_tta_metrics = o_metrics
    else:
        final_w = [round(1.0 / k, 4) for _ in range(k)]
        final_tta_metrics = u_metrics

    # Normalize rounded weights to sum cleanly to 1.0
    w_sum = sum(final_w)
    final_w = [round(w / w_sum, 4) for w in final_w]

    raw_blend = sum(wi * p for wi, p in zip(final_w, calibrated_probs_raw))
    raw_metrics = compute_metrics_bundle(raw_blend, y_true_ref)

    # Check whether Raw single-view or 4-View TTA achieves higher unseen-driver accuracy / lower log-loss
    use_tta_primary = (final_tta_metrics["accuracy"] > raw_metrics["accuracy"]) or (
        final_tta_metrics["accuracy"] == raw_metrics["accuracy"]
        and final_tta_metrics["log_loss"] <= raw_metrics["log_loss"]
    )
    primary_metrics = final_tta_metrics if use_tta_primary else raw_metrics

    for m, w in zip(member_specs, final_w):
        m["weight"] = w

    total_params = round(sum(m["params_millions"] for m in member_specs), 2)
    est_raw_ms = round(sum(by_id[r]["latency_ms_per_image"] for r in run_ids), 2)
    est_tta_ms = round(sum(by_id[r]["tta_latency_ms_per_image"] for r in run_ids), 2)

    # Identify strongest spatial backbone for Grad-CAM++ (prefer highest-accuracy ConvNeXt / CAFormer)
    spatial_members = [
        m for m in member_specs if "convnext" in m["backbone"].lower() or "caformer" in m["backbone"].lower()
    ]
    gradcam_member = (
        max(spatial_members, key=lambda x: x["individual_tta_accuracy"])
        if spatial_members
        else member_specs[0]
    )

    ensemble_cfg = {
        "ensemble_run_id": ensemble_run_id,
        "name": ensemble_name,
        "default_tta": bool(use_tta_primary),
        "members": member_specs,
        "gradcam_member_run_id": gradcam_member["run_id"],
        "fast_single_member_run_id": max(
            member_specs,
            key=lambda x: max(x["individual_tta_accuracy"], by_id[x["run_id"]].get("raw_single_view_accuracy", 0.0)),
        )["run_id"],
    }
    ENSEMBLE_CONFIG_PATH.write_text(json.dumps(ensemble_cfg, indent=2), encoding="utf-8")

    entry = {
        "run_id": ensemble_run_id,
        "iteration": iteration,
        "name": ensemble_name,
        "backbone": " + ".join(m["backbone"] for m in member_specs),
        "input_size": max(m["img_size"] for m in member_specs),
        "channels": 3,
        "params_millions": total_params,
        "split_protocol": by_id[run_ids[0]]["split_protocol"],
        "unseen_driver_accuracy": primary_metrics["accuracy"],
        "raw_single_view_accuracy": raw_metrics["accuracy"],
        "tta_accuracy": final_tta_metrics["accuracy"],
        "macro_f1": primary_metrics["macro_f1"],
        "weighted_f1": primary_metrics["weighted_f1"],
        "log_loss": primary_metrics["log_loss"],
        "raw_log_loss": raw_metrics["log_loss"],
        "tta_log_loss": final_tta_metrics["log_loss"],
        "ece": primary_metrics["ece"],
        "tta_enabled": bool(use_tta_primary),
        "latency_ms_per_image": est_raw_ms,
        "tta_latency_ms_per_image": est_tta_ms,
        "device": by_id[run_ids[0]]["device"],
        "confusion_matrix": primary_metrics["confusion_matrix"],
        "top_confusions": primary_metrics["top_confusions"],
        "per_class_report": primary_metrics["per_class_report"],
        "weights": final_w,
        "notes": f"Temperature-scaled multi-family probability blend ({'4-view TTA' if use_tta_primary else 'Full-frame'} primary).",
    }

    log = [e for e in log if e.get("run_id") != ensemble_run_id]
    log.append(entry)
    log.sort(key=lambda x: x["iteration"])
    EXPERIMENT_LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")

    # Determine overall champion across all runs
    champion = max(
        [e for e in log if e["iteration"] > 0],
        key=lambda e: (e["unseen_driver_accuracy"], -e["log_loss"]),
    )
    legacy = next((e for e in log if e["run_id"] == "run_0_legacy_cnn"), None)

    metrics_payload = {
        "champion": champion,
        "legacy_baseline": legacy,
        "ensemble_config": ensemble_cfg,
        "experiments": log,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\n=== ENSEMBLE RESULTS ({ensemble_name}) ===")
    print("Weights:", dict(zip(run_ids, final_w)))
    print(f"Raw Single-View Acc : {raw_metrics['accuracy']*100:.2f}% | LogLoss: {raw_metrics['log_loss']:.4f}")
    print(f"4-View TTA Acc      : {final_tta_metrics['accuracy']*100:.2f}% | Macro-F1: {final_tta_metrics['macro_f1']:.4f} | LogLoss: {final_tta_metrics['log_loss']:.4f} | ECE: {final_tta_metrics['ece']:.4f}")
    print("Top Confusion Pairs :")
    for c in final_tta_metrics["top_confusions"][:5]:
        print(f"  {c['actual_id']} ({c['actual_label']}) -> {c['predicted_id']} ({c['predicted_label']}): {c['count']}")
    return entry


@torch.no_grad()
def generate_pseudo_labels(
    run_ids: list[str],
    weights: list[float],
    out_npz: Path,
    conf_threshold: float = 0.92,
) -> None:
    """Generate high-confidence calibrated pseudo-labels on unlabeled data/imgs/test/*.jpg ONLY."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (USE_BF16 and device.type == "cuda") else torch.float32

    test_files = sorted(TEST_IMGS_DIR.glob("*.jpg"))
    rel_paths = [str(p.relative_to(ROOT_DIR)).replace("\\", "/") for p in test_files]

    accum_probs = np.zeros((len(test_files), NUM_CLASSES), dtype=np.float64)

    for rid, w in zip(run_ids, weights):
        ckpt = torch.load(ARTIFACTS_DIR / f"{rid}.pt", map_location="cpu", weights_only=False)
        meta = ckpt["meta"]
        temp = float(meta.get("temperature_tta", 1.0))
        model = VigilDriveNet(
            backbone_name=meta["backbone"],
            num_classes=NUM_CLASSES,
            pretrained=False,
            drop_path_rate=0.0,
            grad_checkpointing=False,
        ).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()

        model_probs = []
        chunk = []
        for p in test_files:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            chunk.append(build_tta_tensors(rgb, meta["img_size"]))
            if len(chunk) == 8:
                batch_t = torch.cat(chunk, dim=0).to(device, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    logits = model(batch_t).float().view(len(chunk), 4, NUM_CLASSES).mean(dim=1)
                    probs = torch.softmax(logits / temp, dim=1)
                model_probs.append(probs.cpu().numpy())
                chunk.clear()
        if chunk:
            batch_t = torch.cat(chunk, dim=0).to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(batch_t).float().view(len(chunk), 4, NUM_CLASSES).mean(dim=1)
                probs = torch.softmax(logits / temp, dim=1)
            model_probs.append(probs.cpu().numpy())

        accum_probs += w * np.concatenate(model_probs, axis=0)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    max_conf = np.max(accum_probs, axis=1)
    keep = max_conf >= conf_threshold
    kept_paths = np.array([rel_paths[i] for i in range(len(rel_paths)) if keep[i]])
    kept_probs = accum_probs[keep].astype(np.float32)

    np.savez_compressed(out_npz, paths=kept_paths, probs=kept_probs)
    print(f"Pseudo-labeled {len(kept_paths)}/{len(test_files)} test frames at threshold>={conf_threshold}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-ids", nargs="+", required=True)
    p.add_argument("--ensemble-id", default="run_champion_ensemble")
    p.add_argument("--ensemble-name", default="VigilDrive Calibrated Multi-Family Ensemble")
    p.add_argument("--iteration", type=int, default=99)
    p.add_argument("--generate-pseudo", action="store_true")
    p.add_argument("--threshold", type=float, default=0.92)
    p.add_argument("--out-npz", default=str(ARTIFACTS_DIR / "test_pseudo_labels.npz"))
    args = p.parse_args()

    res = build_ensemble(args.run_ids, args.ensemble_id, args.ensemble_name, args.iteration)
    if args.generate_pseudo:
        generate_pseudo_labels(args.run_ids, res["weights"], Path(args.out_npz), args.threshold)


if __name__ == "__main__":
    main()
