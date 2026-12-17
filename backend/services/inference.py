"""Production PyTorch inference engine with ensemble blending, TTA, and Grad-CAM++ XAI."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ml.config import (
    ARTIFACTS_DIR,
    BEHAVIOR_METADATA,
    CLASS_NAMES,
    ENSEMBLE_CONFIG_PATH,
    EXPERIMENT_LOG_PATH,
    METRICS_PATH,
    NUM_CLASSES,
    ROOT_DIR,
    USE_BF16,
)
from ml.dataset import build_tta_tensors, get_val_transforms
from ml.gradcam import GradCAMPlusPlus
from ml.models import VigilDriveNet


class LoadedMember:
    def __init__(self, spec: dict[str, Any], device: torch.device) -> None:
        self.run_id: str = spec["run_id"]
        self.name: str = spec["name"]
        self.backbone: str = spec["backbone"]
        self.img_size: int = int(spec["img_size"])
        self.weight: float = float(spec["weight"])
        self.temp_raw: float = float(spec.get("temperature_raw", 1.0))
        self.temp_tta: float = float(spec.get("temperature_tta", 1.0))

        ckpt_path = ROOT_DIR / spec["checkpoint"]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = VigilDriveNet(
            backbone_name=self.backbone,
            num_classes=NUM_CLASSES,
            pretrained=False,
            drop_path_rate=0.0,
            grad_checkpointing=False,
        ).to(device)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        self.val_transform = get_val_transforms(self.img_size)


class VigilDriveInferenceEngine:
    """Thread-safe inference engine serving ensemble, fast single-model, and Grad-CAM++."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_dtype = torch.bfloat16 if (USE_BF16 and self.device.type == "cuda") else torch.float32
        self._lock = threading.Lock()

        if not ENSEMBLE_CONFIG_PATH.exists():
            raise FileNotFoundError(
                f"Ensemble configuration not found at {ENSEMBLE_CONFIG_PATH}. Run ML training first."
            )

        self.ensemble_cfg = json.loads(ENSEMBLE_CONFIG_PATH.read_text(encoding="utf-8"))
        self.members: list[LoadedMember] = [
            LoadedMember(spec, self.device) for spec in self.ensemble_cfg["members"]
        ]

        fast_id = self.ensemble_cfg.get("fast_single_member_run_id")
        self.fast_member = next((m for m in self.members if m.run_id == fast_id), self.members[0])

        cam_id = self.ensemble_cfg.get("gradcam_member_run_id")
        self.gradcam_member = next((m for m in self.members if m.run_id == cam_id), self.members[0])
        self.gradcam = GradCAMPlusPlus(
            model=self.gradcam_member.model,
            img_size=self.gradcam_member.img_size,
            device=self.device,
        )
        self.device_label = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros((240, 320, 3), dtype=np.uint8)
        with self._lock:
            self._infer_member_probs(self.fast_member, dummy, use_tta=False)

    def _infer_member_probs(
        self,
        member: LoadedMember,
        img_rgb: np.ndarray,
        use_tta: bool,
    ) -> np.ndarray:
        with torch.no_grad():
            if use_tta:
                batch = build_tta_tensors(img_rgb, member.img_size).to(self.device, non_blocking=True)
                with torch.amp.autocast(
                    self.device.type, dtype=self.amp_dtype, enabled=self.device.type == "cuda"
                ):
                    logits = member.model(batch).float().mean(dim=0, keepdim=True)
                temp = member.temp_tta
            else:
                tensor = member.val_transform(image=img_rgb)["image"].unsqueeze(0).to(
                    self.device, non_blocking=True
                )
                with torch.amp.autocast(
                    self.device.type, dtype=self.amp_dtype, enabled=self.device.type == "cuda"
                ):
                    logits = member.model(tensor).float()
                temp = member.temp_raw

            probs = torch.softmax(logits / temp, dim=1).squeeze(0).cpu().numpy()
        return probs

    @staticmethod
    def decode_image(raw_bytes: bytes) -> np.ndarray:
        if not raw_bytes:
            raise ValueError("Empty image payload.")
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image. Upload a valid JPEG, PNG, or WebP file.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def predict(
        self,
        raw_bytes: bytes,
        mode: str = "ensemble",
        tta: bool = True,
        gradcam: bool = True,
    ) -> dict[str, Any]:
        img_rgb = self.decode_image(raw_bytes)
        h, w = img_rgb.shape[:2]

        with self._lock:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            if mode == "fast":
                probs = self._infer_member_probs(self.fast_member, img_rgb, use_tta=tta)
            else:
                probs = np.zeros(NUM_CLASSES, dtype=np.float64)
                for m in self.members:
                    probs += m.weight * self._infer_member_probs(m, img_rgb, use_tta=tta)
                probs /= float(np.sum(probs))

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            pred_idx = int(np.argmax(probs))
            gradcam_b64 = None
            if gradcam:
                heatmap, _ = self.gradcam.compute_heatmap(img_rgb, target_class=pred_idx)
                gradcam_b64 = GradCAMPlusPlus.render_overlay_base64(img_rgb, heatmap, alpha=0.50)

        cid = CLASS_NAMES[pred_idx]
        meta = BEHAVIOR_METADATA[cid]

        prob_list = [
            {
                "class_id": CLASS_NAMES[i],
                "class_index": i,
                "label": BEHAVIOR_METADATA[CLASS_NAMES[i]].label,
                "probability": round(float(probs[i]), 6),
                "risk_tier": BEHAVIOR_METADATA[CLASS_NAMES[i]].risk_tier,
            }
            for i in range(NUM_CLASSES)
        ]
        prob_list.sort(key=lambda x: x["probability"], reverse=True)

        return {
            "class_id": cid,
            "class_index": pred_idx,
            "label": meta.label,
            "confidence": round(float(probs[pred_idx]), 6),
            "risk_tier": meta.risk_tier,
            "severity_score": meta.severity_score,
            "recommendation": meta.recommendation,
            "probabilities": prob_list,
            "latency_ms": round(latency_ms, 2),
            "device": self.device_label,
            "model_mode": "fast" if mode == "fast" else "ensemble",
            "tta_enabled": bool(tta),
            "gradcam_base64": gradcam_b64,
            "image_width": int(w),
            "image_height": int(h),
        }
