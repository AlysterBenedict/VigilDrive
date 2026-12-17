# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: React 19 + TypeScript + Vite frontend paired with a FastAPI + PyTorch CUDA inference backend

## Users

- Automotive safety engineers, ML practitioners, and fleet safety evaluators inspecting driver distraction behavior in real time or reviewing model generalization benchmarks.
- End users testing single cabin photographs, curated sample frames, multi-frame fleet batches, or live webcam feeds.

## Product Purpose

VigilDrive is a 10-class distracted driver detection and explainability system built on the State Farm Distracted Driver dataset (`c0`–`c9`). It classifies driver posture and hand/gaze activity across unseen drivers, assigns risk severity with actionable cabin guidance, and renders Grad-CAM++ attention overlays showing exactly which pixels drove each prediction.

## Positioning

Unlike leaky frame-random classifiers that memorize individual drivers and clothing, VigilDrive is trained and benchmarked strictly under a driver-disjoint evaluation protocol (16 training drivers, 4 completely unseen validation drivers) using an ensemble of modern pretrained ConvNet, Masked-Image-Modeling Vision Transformer, and Hybrid Conv-Attention backbones with temperature scaling and orientation-preserving Test-Time Augmentation.

## Operating Context

- Desktop and laptop workstations (supporting both bright daylight testing labs and dark-cabin monitoring environments via first-class Light and Dark modes).
- Supports four primary workflows: single-image drag-and-drop inspection, one-click curated unseen-driver sample testing, live browser webcam classification, and multi-image batch fleet auditing, plus a transparent model benchmark and 10×10 confusion matrix explorer.

## Capabilities and Constraints

- 10 behavior classes (`c0` Safe driving through `c9` Talking to passenger), mapped to four risk tiers: Safe, Moderate, High, and Critical.
- Strict left/right orientation preservation: horizontal mirroring is never applied during training or TTA because left-hand and right-hand phone/texting behaviors are distinct classes.
- Grad-CAM++ spatial attention overlays synthesized on-demand by the backend and adjustable in the UI.
- Real inference runs locally on NVIDIA RTX 4060 CUDA (with automatic CPU fallback) via FastAPI; metrics shown in the benchmark explorer come exclusively from `ml/artifacts/metrics.json` and `ml/artifacts/experiment_log.json`.

## Brand Commitments

- Brand / product name: `VigilDrive`
- First-class Light Mode and Dark Mode toggleable in the interface.
- All displayed metrics, latencies, and confusion matrices must be genuine outputs from the trained pipeline—zero fabricated testimonials, pricing, customers, or synthetic accuracy numbers.

## Evidence on Hand

- `data/samples/` — 12 curated real cabin frames (10 across `c0`–`c9` from the 4 unseen validation drivers plus 2 unlabeled test frames).
- `ml/artifacts/experiment_log.json` & `ml/artifacts/metrics.json` — verified Run 0 legacy baseline vs. iterative SOTA model training benchmarks, per-class metrics, and 10×10 confusion matrices.
- `docs/Documentation.docx` — original technical documentation.

## Product Principles

1. Prove before claiming: show live cabin classification, calibrated class probabilities, and Grad-CAM++ attention directly in the experience.
2. Honest generalization: always compare unseen-driver metrics transparently against the legacy baseline.
3. Explainability alongside confidence: every prediction pairs a risk tier and safety recommendation with pixel-level attention evidence.
4. Responsive clarity across lighting conditions: equal precision and legibility in both Light and Dark modes.
