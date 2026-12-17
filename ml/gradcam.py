"""Grad-CAM++ Explainable AI heatmap generator for VigilDrive spatial models."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ml.config import IMAGENET_MEAN, IMAGENET_STD


def _preprocess_rgb(img_rgb: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    resized = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return tensor


class GradCAMPlusPlus:
    """Computes Grad-CAM++ attention maps from the final spatial feature tensor of VigilDriveNet."""

    def __init__(self, model: torch.nn.Module, img_size: int, device: torch.device) -> None:
        self.model = model
        self.img_size = img_size
        self.device = device
        self.model.eval()
        if hasattr(self.model, "backbone") and hasattr(self.model.backbone, "set_grad_checkpointing"):
            try:
                self.model.backbone.set_grad_checkpointing(False)
            except Exception:
                pass

    def compute_heatmap(
        self,
        img_rgb: np.ndarray,
        target_class: Optional[int] = None,
    ) -> tuple[np.ndarray, int]:
        """Compute normalized [0, 1] Grad-CAM++ heatmap at original image resolution."""
        orig_h, orig_w = img_rgb.shape[:2]
        x = _preprocess_rgb(img_rgb, self.img_size, self.device)
        x.requires_grad_(True)

        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            features = self.model.backbone.forward_features(x)
            # Ensure spatial layout [B, C, H, W]
            if features.ndim == 3:
                # Token sequence [B, N, C] fallback (e.g., ViT without CLS or with CLS)
                b, n, c = features.shape
                side = int(np.sqrt(n))
                if side * side == n:
                    spatial = features.transpose(1, 2).reshape(b, c, side, side)
                else:
                    side = int(np.sqrt(n - 1))
                    spatial = features[:, 1:, :].transpose(1, 2).reshape(b, c, side, side)
                spatial.retain_grad()
                pooled = self.model.backbone.forward_head(features, pre_logits=True)
            else:
                spatial = features
                spatial.retain_grad()
                pooled = self.model.backbone.forward_head(spatial, pre_logits=True)

            logits = self.model.head(pooled)
            if target_class is None:
                target_class = int(torch.argmax(logits, dim=1).item())

            score = logits[0, target_class]
            score.backward()

        grads = spatial.grad
        acts = spatial.detach()
        if grads is None:
            return np.zeros((orig_h, orig_w), dtype=np.float32), target_class

        grads = grads.detach().float()
        acts = acts.float()

        # Grad-CAM++ analytical weighting
        grads_sq = grads.pow(2)
        grads_cube = grads.pow(3)
        sum_acts_grads_cube = torch.sum(acts * grads_cube, dim=(2, 3), keepdim=True)
        eps = 1e-8
        alpha_num = grads_sq
        alpha_denom = 2.0 * grads_sq + sum_acts_grads_cube + eps
        alpha = torch.where(grads != 0, alpha_num / alpha_denom, torch.zeros_like(grads))

        positive_grads = F.relu(grads)
        weights = torch.sum(alpha * positive_grads, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * acts, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(cam, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros((orig_h, orig_w), dtype=np.float32)

        return cam_np.astype(np.float32), target_class

    @staticmethod
    def render_overlay_base64(
        img_rgb: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.48,
    ) -> str:
        """Blend Turbo-style colormap heatmap onto RGB image and return base64 PNG data string."""
        hm_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        colored_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_TURBO)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

        # Weight blending by activation intensity so low-relevance background stays crisp
        weight_map = (heatmap[..., None] * alpha).astype(np.float32)
        blended = (
            img_rgb.astype(np.float32) * (1.0 - weight_map)
            + colored_rgb.astype(np.float32) * weight_map
        )
        blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)

        pil_img = Image.fromarray(blended_uint8)
        buf = BytesIO()
        pil_img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")
