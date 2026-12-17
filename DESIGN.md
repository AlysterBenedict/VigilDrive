# VigilDrive Design System

## Visual World & Mode Strategy
VigilDrive uses an **Automotive Proving-Ground Optical Calibration Bench** visual system built for high-clarity daylight evaluation (**Light Mode**) and low-glare cabin monitoring (**Dark Mode**). Both modes use semantic CSS custom properties defined in `frontend/src/styles/tokens.css` and switch without page flicker via an inline bootstrap script in `frontend/index.html` (`?theme=light|dark`, `localStorage("vigildrive-theme")`, and `prefers-color-scheme`).

## Color Tokens

### Light Mode (`:root`)
- Ground: `#f3f5f8` (`--bg-ground`)
- Elevated Specimen Surface: `#ffffff` (`--bg-surface`)
- Secondary / Toolbar Surface: `#e8edf4` (`--bg-surface-alt`)
- Recessed Stage: `#dfe6ef` (`--bg-recessed`)
- Primary Ink: `#0e1726` (`--text-primary`)
- Secondary Ink: `#3f4d63` (`--text-secondary`)
- Muted Ink: `#5a687e` (`--text-muted`)
- Primary Action / Active Cobalt: `#0b63ce` (`--accent-primary`), hover `#0952ac`
- Semantic Risk States:
  - Safe: `#0d8a5a` (`--status-safe`)
  - Moderate: `#b86a00` (`--status-moderate`)
  - High: `#cf4a15` (`--status-high`)
  - Critical: `#c8232c` (`--status-critical`)

### Dark Mode (`[data-theme="dark"]`)
- Ground: `#090d14` (`--bg-ground`)
- Instrument Surface: `#111824` (`--bg-surface`)
- Secondary / Toolbar Surface: `#182233` (`--bg-surface-alt`)
- Recessed Stage: `#0e141f` (`--bg-recessed`)
- Primary Ink: `#edf2f8` (`--text-primary`)
- Secondary Ink: `#b5c2d4` (`--text-secondary`)
- Muted Ink: `#8b9bb2` (`--text-muted`)
- Primary Action / Active Azure: `#52a2ff` (`--accent-primary`), hover `#73b5ff`
- Semantic Risk States:
  - Safe: `#28c78d` (`--status-safe`)
  - Moderate: `#f3a833` (`--status-moderate`)
  - High: `#ff7a45` (`--status-high`)
  - Critical: `#ff5964` (`--status-critical`)

## Typography
- **Display**: `Bricolage Grotesque` (weights `500–800`, tight `-0.03em` to `-0.035em` display tracking)
- **Body & UI**: `Public Sans` (weights `400–700`, `1.55` base line-height)
- **Tabular Measurements & Class IDs**: `JetBrains Mono` (`font-variant-numeric: tabular-nums` via `.tabular` and `.class-code-pill`)

## Layout & Component Grammar
- Single-row sticky header (`64px`) with custom SVG optical reticle mark, direct section anchors, live CUDA/ensemble status indicator, and Light/Dark theme switch.
- Asymmetric two-zone opening thesis pairing the headline, baseline-to-champion generalization ledger, and live Grad-CAM++ specimen stage above the fold.
- Two-column Driver Behavior Inspector (`1.12fr` optical viewport with upload/samples/webcam + Grad-CAM++ opacity & split-compare controls alongside `0.88fr` fixed-slot 10-class probability readout).
- Tabular Batch Fleet Audit and Benchmark Explorer with interactive 10×10 Confusion Matrix toggling between Champion Ensemble and Legacy Baseline.
- Reduced motion respected globally via `<MotionConfig reducedMotion="user">` and `@media (prefers-reduced-motion: reduce)`.
