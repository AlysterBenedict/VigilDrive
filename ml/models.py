"""SOTA model factory, Multi-Sample Dropout head, LLRD parameter grouping, and EMA utilities."""

from __future__ import annotations

import copy
import re
from typing import Iterable

import timm
import torch
import torch.nn as nn


class MultiSampleDropoutHead(nn.Module):
    """Five-branch Multi-Sample Dropout head for strong unseen-driver generalization."""

    def __init__(
        self,
        in_features: int,
        num_classes: int = 10,
        dropout_rates: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6),
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in dropout_rates])
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        logits = sum(self.fc(drop(x)) for drop in self.dropouts) / len(self.dropouts)
        return logits


class VigilDriveNet(nn.Module):
    """Unified classification network wrapping any timm backbone + Multi-Sample Dropout head."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 10,
        pretrained: bool = True,
        drop_path_rate: float = 0.25,
        grad_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            try:
                self.backbone.set_grad_checkpointing(True)
            except Exception:
                pass
        in_features = self.backbone.num_features
        self.head = MultiSampleDropoutHead(in_features=in_features, num_classes=num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


def _infer_layer_id(name: str, max_layers: int = 24) -> int:
    """Heuristically map parameter name to monotonic depth index for LLRD."""
    # Check hierarchical stages.<s_idx>.blocks.<b_idx> BEFORE bare blocks.<idx> (ConvNeXt / CAFormer)
    m_stage = re.search(r"stages\.(\d+)\.blocks\.(\d+)", name)
    if m_stage:
        return int(m_stage.group(1)) * 6 + int(m_stage.group(2)) + 1

    m_block = re.search(r"blocks\.(\d+)", name)
    if m_block:
        return int(m_block.group(1)) + 1

    m_layer = re.search(r"layers\.(\d+)", name)
    if m_layer:
        return int(m_layer.group(1)) + 1

    if any(k in name for k in ("stem", "patch_embed")):
        return 0
    if any(k in name for k in ("head", "fc_norm", "norm.")):
        return max_layers
    return max_layers // 2


def build_optimizer_param_groups(
    model: VigilDriveNet,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 0.02,
    llrd: float = 0.85,
) -> list[dict]:
    """Create AdamW param groups with weight-decay exclusions and LLRD."""
    no_decay_keywords = ("bias", "norm", "gamma", "beta", "pos_embed", "cls_token", "rel_pos")

    # Discover max depth among backbone params
    backbone_depths = {
        name: _infer_layer_id(name)
        for name, p in model.backbone.named_parameters()
        if p.requires_grad
    }
    max_depth = max(backbone_depths.values(), default=1)

    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_no_decay = param.ndim <= 1 or any(k in name.lower() for k in no_decay_keywords)
        wd = 0.0 if is_no_decay else weight_decay

        if name.startswith("head."):
            lr = head_lr
        else:
            rel_name = name.removeprefix("backbone.")
            depth = backbone_depths.get(rel_name, max_depth)
            decay_steps = max(0, max_depth - depth)
            lr = backbone_lr * (llrd ** decay_steps)

        key = (round(lr, 12), wd)
        grouped.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in grouped.items()
    ]


class ModelEMA:
    """Clean Exponential Moving Average tracker on GPU/CPU matching model device."""

    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v.to(ema_v.dtype), alpha=1.0 - self.decay)
            else:
                ema_v.copy_(model_v)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
