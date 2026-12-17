"""Export the best single spatial VigilDrive model to ONNX and verify ONNX Runtime numerical parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ml.config import ARTIFACTS_DIR, NUM_CLASSES


def export_to_onnx(ckpt_path: Path, out_path: Path | None = None) -> Path:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    img_size = int(meta["img_size"])

    from ml.models import VigilDriveNet

    model = VigilDriveNet(
        backbone_name=meta["backbone"],
        num_classes=NUM_CLASSES,
        pretrained=False,
        drop_path_rate=0.0,
        grad_checkpointing=False,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    if out_path is None:
        out_path = ARTIFACTS_DIR / "vigildrive_best_single.onnx"

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(dummy).numpy()

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"image": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"Exported ONNX to {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)")
    print(f"PyTorch vs ONNX Runtime max abs diff: {max_diff:.6e}")
    assert max_diff < 1e-3, f"ONNX parity check failed: {max_diff}"
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    export_to_onnx(Path(args.checkpoint), Path(args.out) if args.out else None)
