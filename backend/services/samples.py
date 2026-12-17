"""Curated unseen cabin sample management service."""

from __future__ import annotations

import json
from pathlib import Path

from ml.config import SAMPLES_DIR, SAMPLES_MANIFEST_PATH


def list_samples() -> list[dict]:
    if not SAMPLES_MANIFEST_PATH.exists():
        return []
    raw = json.loads(SAMPLES_MANIFEST_PATH.read_text(encoding="utf-8"))
    out = []
    for item in raw:
        fn = item["filename"]
        if (SAMPLES_DIR / fn).exists():
            out.append({**item, "url": f"/api/samples/{fn}"})
    return out


def resolve_sample_path(filename: str) -> Path | None:
    safe_name = Path(filename).name
    if safe_name != filename:
        return None
    target = (SAMPLES_DIR / safe_name).resolve()
    if target.parent != SAMPLES_DIR.resolve() or not target.exists():
        return None
    return target
