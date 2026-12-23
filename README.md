# VigilDrive — Unseen-Driver Distraction Detection & Grad-CAM++ Vision

VigilDrive is a 10-class distracted driver behavior classification, explainability (Grad-CAM++), and fleet auditing platform built on the State Farm Distracted Driver dataset (`c0`–`c9`).

## Repository Structure

```text
sic/
├── ml/                      # Core PyTorch/timm ML training, evaluation, XAI & ONNX export
│   ├── config.py            # Dynamic paths, 10-class metadata, risk tiers, RTX 4060 settings
│   ├── dataset.py           # Deduplicated CSV loader, driver-disjoint StratifiedGroupKFold, Albumentations
│   ├── models.py            # timm backbone factory, Multi-Sample Dropout head, LLRD, ModelEMA
│   ├── train.py             # BF16 mixed-precision training loop (AdamW, Cosine LR, Mixup, EMA)
│   ├── evaluate.py          # Unseen-driver evaluation, TTA, ECE, temperature scaling, confusion diagnostics
│   ├── ensemble.py          # Multi-family probability blend optimizer & Noisy-Student pseudo-labeling
│   ├── benchmark_legacy.py  # Apples-to-apples driver-disjoint baseline benchmark of legacy 64x64 CNN
│   ├── gradcam.py           # Grad-CAM++ spatial attention heatmap generator
│   ├── export_onnx.py       # ONNX opset-17 export & ONNX Runtime numerical parity check
│   └── artifacts/           # Trained checkpoints (.pt), ONNX model, metrics.json, experiment_log.json
├── backend/                 # FastAPI + PyTorch CUDA inference & telemetry API
│   ├── main.py              # REST endpoints (/api/health, /api/model-info, /api/samples, /api/predict*)
│   ├── schemas.py           # Pydantic v2 response models
│   ├── services/
│   │   ├── inference.py     # Calibrated ensemble & fast single-model inference + Grad-CAM++ synthesis
│   │   └── samples.py       # Curated unseen cabin frames
│   └── requirements.txt
├── frontend/                # React 19 + TypeScript + Vite web application (Light & Dark modes)
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
├── data/                    # Deduplicated CSVs, curated samples/, and imgs/ (gitignored)
├── docs/                    # Documentation.docx
├── PRODUCT.md
├── DESIGN.md
└── README.md
```

## ML Audit & Unseen-Driver Generalization Progression

The original notebook reported **98.23%** accuracy using a random 80/20 frame split on `64×64` grayscale `uint8` images, leaking sequential video frames of the same 20 drivers across train and validation. Under a strict **Driver-Disjoint Split** (`16` training drivers / `14,412` images vs. `4` completely unseen validation drivers `p041, p047, p050, p064` / `3,050` images) and deduplicating `driver_imgs_list.csv` (`34,924 → 17,462` unique frames):

| Iter | Run / Architecture | Input | Unseen-Driver Acc | Macro F1 | Log-Loss | ECE |
|---:|---|---|---:|---:|---:|---:|
| 0 | Legacy 4-Layer Scratch CNN (`benchmark_legacy.py`) | 64px Gray | **54.26%** | 0.5379 | 2.6753 | 0.3028 |
| 1 | `convnext_small.fb_in22k_ft_in1k_384` | 384px RGB | **92.30%** | 0.9222 | 0.2674 | 0.0119 |
| 2 | `eva02_small_patch14_336.mim_in22k_ft_in1k` | 336px RGB | **89.31%** | 0.8901 | 0.3286 | 0.0141 |
| 3 | `caformer_s36.sail_in22k_ft_in1k_384` | 384px RGB | **93.11%** *(93.54% single)* | 0.9315 | 0.2924 | 0.0176 |
| 4 | 3-Family Supervised Ensemble (ConvNeXt + EVA-02 + CAFormer) | 384px RGB | **94.00%** | 0.9401 | 0.2362 | 0.0391 |
| 5 | `convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384` + Noisy-Student (`3,863` unlabeled test frames) | 384px RGB | **94.36%** *(94.43% single)* | 0.9414 | 0.2631 | 0.0161 |
| 7 | `caformer_s36.sail_in22k_ft_in1k_384` + Noisy-Student | 384px RGB | **93.21%** *(93.28% single)* | 0.9325 | 0.2949 | 0.0227 |
| **8** | **VigilDrive Champion 4-Family Ensemble** (ConvNeXt-Small + EVA-02 + ConvNeXt-Base CLIP + CAFormer-S36 NS) | **384px RGB** | **94.52%** | **0.9434** | **0.2306** | **0.0337** |

- **ONNX Export**: `ml/artifacts/vigildrive_best_single.onnx` (`334.3 MB`, opset 17) verified against PyTorch with `max_abs_diff = 4.65e-6`.
- **No Horizontal Flipping**: Strictly disabled in training and TTA to preserve left-hand vs. right-hand class labels (`c1`/`c3` and `c2`/`c4`).

---

## Launch Commands (PowerShell)

Open **two** PowerShell terminals in `c:\Users\bened\Documents\Alyster Coding\PROJECTS\sic`:

### 1. Start the Backend API (`metrics` conda environment)

```powershell
conda activate metrics
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

*(Or directly without `conda activate`: `& "C:\Users\bened\anaconda3\envs\metrics\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`)*

### 2. Start the Frontend (`React + TypeScript + Vite`)

```powershell
.\start-frontend.ps1
```

*(You can also run `.\start-frontend.ps1 build` or `.\start-frontend.ps1 preview`. The script automatically picks up `C:\Users\bened\tools\node-v24.22.1` without needing to paste `$env:PATH`.)*

Then open **http://127.0.0.1:5173** in your browser.

---

## Re-running ML Evaluation / ONNX Export

```powershell
conda activate metrics
python -u -m ml.evaluate --checkpoint ml/artifacts/run_5_convnext_base_clip_ns.pt
python -u -m ml.export_onnx --checkpoint ml/artifacts/run_5_convnext_base_clip_ns.pt
```
