"""SOTA PyTorch BF16 GPU training pipeline with AdamW, LLRD, Mixup/CutMix, EMA, and unseen-driver validation."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from timm.data.mixup import Mixup
from timm.loss import SoftTargetCrossEntropy
from torch.utils.data import DataLoader

from ml.config import (
    ARTIFACTS_DIR,
    NUM_CLASSES,
    NUM_WORKERS,
    PERSISTENT_WORKERS,
    PIN_MEMORY,
    PREFETCH_FACTOR,
    SEED,
    USE_BF16,
)
from ml.dataset import (
    DriverBehaviorDataset,
    get_train_transforms,
    get_val_transforms,
    load_split_dataframes,
    worker_init_fn,
)
from ml.evaluate import evaluate_checkpoint
from ml.models import ModelEMA, VigilDriveNet, build_optimizer_param_groups, count_parameters


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_cosine_lr(
    optimizer: torch.optim.Optimizer,
    base_lrs: list[float],
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> None:
    if step < warmup_steps:
        scale = float(step + 1) / float(max(1, warmup_steps))
    else:
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        scale = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = base_lr * scale


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(imgs)
            loss = F.cross_entropy(logits.float(), labels)
        bs = imgs.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
        targets_all.append(labels.cpu().numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    acc = float(accuracy_score(y_true, y_pred))
    return total_loss / max(1, total_samples), acc


def train_model(args: argparse.Namespace) -> Path:
    seed_everything(SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.88)
    amp_dtype = torch.bfloat16 if (USE_BF16 and device.type == "cuda") else torch.float32

    train_df, val_df, _ = load_split_dataframes()

    train_paths = train_df["rel_path"].tolist()
    train_labels = train_df["label"].tolist()
    soft_targets = None

    # Optional semi-supervised pseudo-labeled frames (from completely unlabeled test drivers only!)
    if args.pseudo_npz:
        pseudo_data = np.load(args.pseudo_npz, allow_pickle=False)
        p_paths = [str(p) for p in pseudo_data["paths"]]
        p_probs = pseudo_data["probs"]  # [M, 10]
        p_hard = np.argmax(p_probs, axis=1).tolist()

        # Combine supervised (hard one-hot smoothed later) + high-confidence pseudo soft targets
        sup_one_hot = np.eye(NUM_CLASSES, dtype=np.float32)[np.array(train_labels)]
        # Smooth supervised targets slightly
        sup_one_hot = sup_one_hot * (1.0 - args.label_smoothing) + args.label_smoothing / NUM_CLASSES
        soft_targets = np.concatenate([sup_one_hot, p_probs.astype(np.float32)], axis=0)
        train_paths = train_paths + p_paths
        train_labels = train_labels + p_hard
        print(f"Loaded {len(p_paths)} pseudo-labeled test frames (total train={len(train_paths)})")

    train_ds = DriverBehaviorDataset(
        train_paths,
        labels=train_labels,
        soft_targets=soft_targets,
        transform=get_train_transforms(args.img_size, aug_level=args.aug_level),
    )
    val_ds = DriverBehaviorDataset(
        val_df["rel_path"].tolist(),
        labels=val_df["label"].tolist(),
        transform=get_val_transforms(args.img_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(args.batch_size, 24),
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
        worker_init_fn=worker_init_fn,
    )

    model = VigilDriveNet(
        backbone_name=args.backbone,
        num_classes=NUM_CLASSES,
        pretrained=True,
        drop_path_rate=args.drop_path,
        grad_checkpointing=not args.no_grad_ckpt,
    ).to(device)

    if args.init_ckpt:
        init_data = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(init_data["state_dict"], strict=True)
        print(f"Initialized weights from {args.init_ckpt}")

    total_params, trainable_params = count_parameters(model)
    print(f"\n{'='*70}")
    print(f"Training {args.run_id}: {args.name}")
    print(f"Backbone: {args.backbone} | Size: {args.img_size}x{args.img_size} | Params: {total_params/1e6:.2f}M")
    print(f"Train samples: {len(train_ds)} | Unseen val samples: {len(val_ds)} | Device: {device} ({amp_dtype})")
    print(f"Batch: {args.batch_size} x grad_accum {args.grad_accum} = {args.batch_size * args.grad_accum} | Epochs: {args.epochs}")
    print(f"{'='*70}")

    param_groups = build_optimizer_param_groups(
        model,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        llrd=args.llrd,
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = int(steps_per_epoch * args.warmup_epochs)

    ema = ModelEMA(model, decay=args.ema_decay)

    mixup_fn = None
    if args.mixup_prob > 0 and soft_targets is None:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            cutmix_minmax=None,
            prob=args.mixup_prob,
            switch_prob=0.5 if args.cutmix_alpha > 0 else 0.0,
            mode="batch",
            label_smoothing=args.label_smoothing,
            num_classes=NUM_CLASSES,
        )
        criterion: nn.Module = SoftTargetCrossEntropy()
    elif soft_targets is not None:
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_score = -1.0
    best_val_loss = 1e9
    epochs_no_improve = 0
    ckpt_path = ARTIFACTS_DIR / f"{args.run_id}.pt"
    history: list[dict[str, Any]] = []
    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)

        # Turn off Mixup in the final epoch for clean probability calibration
        use_mixup_now = (mixup_fn is not None) and (epoch < args.epochs)

        for step_idx, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            if soft_targets is not None:
                targets = batch["soft_target"].to(device, non_blocking=True)
            else:
                targets = batch["label"].to(device, non_blocking=True)
                if use_mixup_now:
                    imgs, targets = mixup_fn(imgs, targets)

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(imgs)
                if isinstance(criterion, SoftTargetCrossEntropy) and targets.ndim == 1:
                    loss = F.cross_entropy(logits.float(), targets, label_smoothing=args.label_smoothing)
                else:
                    loss = criterion(logits.float(), targets)
                loss_scaled = loss / args.grad_accum

            loss_scaled.backward()

            bs = imgs.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(train_loader):
                set_cosine_lr(optimizer, base_lrs, opt_step, total_opt_steps, warmup_steps)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                opt_step += 1

        train_loss = running_loss / max(1, seen)
        val_loss, val_acc = validate_epoch(model, val_loader, device, amp_dtype)
        ema_loss, ema_acc = validate_epoch(ema.ema, val_loader, device, amp_dtype)
        ep_sec = time.perf_counter() - t_ep

        # Pick best weights between live model and EMA
        if ema_acc > val_acc or (ema_acc == val_acc and ema_loss <= val_loss):
            cand_acc, cand_loss, cand_state, cand_src = ema_acc, ema_loss, ema.ema.state_dict(), "ema"
        else:
            cand_acc, cand_loss, cand_state, cand_src = val_acc, val_loss, model.state_dict(), "raw"

        # Primary selection: highest unseen-driver accuracy (with val_loss tie-break)
        improved = (cand_acc > best_score) or (
            abs(cand_acc - best_score) < 1e-6 and cand_loss < best_val_loss
        )
        mark = ""
        if improved:
            best_score = cand_acc
            best_val_loss = cand_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in cand_state.items()},
                    "meta": {
                        "run_id": args.run_id,
                        "iteration": args.iteration,
                        "name": args.name,
                        "backbone": args.backbone,
                        "img_size": args.img_size,
                        "best_epoch": epoch,
                        "best_source": cand_src,
                        "best_val_acc": round(best_score, 6),
                        "best_val_loss": round(best_val_loss, 6),
                        "notes": args.notes,
                    },
                },
                ckpt_path,
            )
            mark = f" *SAVED ({cand_src})*"
        else:
            epochs_no_improve += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "ema_loss": round(ema_loss, 5),
                "ema_acc": round(ema_acc, 5),
                "seconds": round(ep_sec, 1),
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:5.1f}s) | "
            f"TrainLoss: {train_loss:.4f} | RawVal: {val_acc*100:.2f}% ({val_loss:.4f}) | "
            f"EMAVal: {ema_acc*100:.2f}% ({ema_loss:.4f}){mark}",
            flush=True,
        )

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"Early stopping after {epoch} epochs (no improvement for {args.patience} epochs).", flush=True)
            break

    history_path = ARTIFACTS_DIR / f"{args.run_id}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Release VRAM before running full evaluation
    del model, ema, optimizer, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    evaluate_checkpoint(ckpt_path, update_log=True)
    return ckpt_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--llrd", type=float, default=0.85)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--drop-path", type=float, default=0.25)
    p.add_argument("--aug-level", choices=["standard", "strong"], default="standard")
    p.add_argument("--mixup-prob", type=float, default=0.5)
    p.add_argument("--mixup-alpha", type=float, default=0.25)
    p.add_argument("--cutmix-alpha", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--pseudo-npz", type=str, default=None)
    p.add_argument("--init-ckpt", type=str, default=None)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--notes", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    train_model(parse_args())
