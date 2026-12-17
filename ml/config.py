"""Central configuration, paths, label metadata, and hardware tuning for VigilDrive ML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
IMGS_DIR = DATA_DIR / "imgs"
TRAIN_IMGS_DIR = IMGS_DIR / "train"
TEST_IMGS_DIR = IMGS_DIR / "test"
CSV_PATH = DATA_DIR / "driver_imgs_list.csv"
SAMPLES_DIR = DATA_DIR / "samples"
SAMPLES_MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

ML_DIR = ROOT_DIR / "ml"
ARTIFACTS_DIR = ML_DIR / "artifacts"
SPLIT_MANIFEST_PATH = ARTIFACTS_DIR / "split_manifest.json"
EXPERIMENT_LOG_PATH = ARTIFACTS_DIR / "experiment_log.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
CLASS_METADATA_PATH = ARTIFACTS_DIR / "class_metadata.json"
ENSEMBLE_CONFIG_PATH = ARTIFACTS_DIR / "ensemble_config.json"

SEED = 42
NUM_CLASSES = 10
N_FOLDS = 5
VAL_FOLD = 0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Hardware settings tuned for NVIDIA RTX 4060 (8 GB VRAM) + Intel Core i7-14650HX (24 threads)
NUM_WORKERS = 8
PREFETCH_FACTOR = 4
PIN_MEMORY = True
PERSISTENT_WORKERS = True
USE_BF16 = True

CLASS_NAMES = [f"c{i}" for i in range(NUM_CLASSES)]

ACTIVITY_MAP: dict[str, str] = {
    "c0": "Safe driving",
    "c1": "Texting - right",
    "c2": "Talking on the phone - right",
    "c3": "Texting - left",
    "c4": "Talking on the phone - left",
    "c5": "Operating the radio",
    "c6": "Drinking",
    "c7": "Reaching behind",
    "c8": "Hair and makeup",
    "c9": "Talking to passenger",
}


@dataclass(frozen=True)
class BehaviorMeta:
    class_id: str
    class_index: int
    label: str
    risk_tier: str  # "Safe" | "Moderate" | "High" | "Critical"
    severity_score: int  # 0-100
    recommendation: str


BEHAVIOR_METADATA: dict[str, BehaviorMeta] = {
    "c0": BehaviorMeta(
        class_id="c0",
        class_index=0,
        label="Safe driving",
        risk_tier="Safe",
        severity_score=0,
        recommendation="Driver posture, gaze, and wheel control are nominal. No intervention needed.",
    ),
    "c1": BehaviorMeta(
        class_id="c1",
        class_index=1,
        label="Texting - right",
        risk_tier="Critical",
        severity_score=95,
        recommendation="Immediate visual and manual distraction detected (right-hand texting). Trigger urgent cabin alert.",
    ),
    "c2": BehaviorMeta(
        class_id="c2",
        class_index=2,
        label="Talking on the phone - right",
        risk_tier="Critical",
        severity_score=85,
        recommendation="Handheld phone use detected on right side. Prompt driver to switch to hands-free audio.",
    ),
    "c3": BehaviorMeta(
        class_id="c3",
        class_index=3,
        label="Texting - left",
        risk_tier="Critical",
        severity_score=95,
        recommendation="Immediate visual and manual distraction detected (left-hand texting). Trigger urgent cabin alert.",
    ),
    "c4": BehaviorMeta(
        class_id="c4",
        class_index=4,
        label="Talking on the phone - left",
        risk_tier="Critical",
        severity_score=85,
        recommendation="Handheld phone use detected on left side. Prompt driver to switch to hands-free audio.",
    ),
    "c5": BehaviorMeta(
        class_id="c5",
        class_index=5,
        label="Operating the radio",
        risk_tier="Moderate",
        severity_score=55,
        recommendation="Center-console interaction detected. Advise voice controls or completing adjustment when stopped.",
    ),
    "c6": BehaviorMeta(
        class_id="c6",
        class_index=6,
        label="Drinking",
        risk_tier="High",
        severity_score=72,
        recommendation="Beverage handling impairs one-handed steering control and upward gaze. Issue caution chime.",
    ),
    "c7": BehaviorMeta(
        class_id="c7",
        class_index=7,
        label="Reaching behind",
        risk_tier="Critical",
        severity_score=92,
        recommendation="Severe torso rotation away from forward road view. Trigger immediate high-priority alert.",
    ),
    "c8": BehaviorMeta(
        class_id="c8",
        class_index=8,
        label="Hair and makeup",
        risk_tier="High",
        severity_score=78,
        recommendation="Personal grooming diverts mirror gaze and hand control. Advise pulling over before continuing.",
    ),
    "c9": BehaviorMeta(
        class_id="c9",
        class_index=9,
        label="Talking to passenger",
        risk_tier="Moderate",
        severity_score=48,
        recommendation="Prolonged lateral head turn toward passenger detected. Remind driver to maintain forward scan.",
    ),
}


def class_metadata_dict() -> dict[str, dict]:
    return {
        cid: {
            "class_id": meta.class_id,
            "class_index": meta.class_index,
            "label": meta.label,
            "risk_tier": meta.risk_tier,
            "severity_score": meta.severity_score,
            "recommendation": meta.recommendation,
        }
        for cid, meta in BEHAVIOR_METADATA.items()
    }
