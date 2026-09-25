"""Path resolution for the self-contained Liu baseline package."""
from __future__ import annotations

import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def _find_root() -> Path:
    configured = os.environ.get("NF_ROOT")
    if configured:
        root = Path(configured).expanduser().resolve()
        if not (root / "rewrite" / "src" / "noisefp").is_dir():
            raise SystemExit(f"NF_ROOT is not a NoiseFingerprinting checkout: {root}")
        return root
    for root in (HERE.parent, HERE.parent.parent):
        if (root / "rewrite" / "src" / "noisefp").is_dir():
            return root
    raise SystemExit("cannot find NoiseFingerprinting; set NF_ROOT")


NF = _find_root()
for relative in ("rewrite/src", "zerotrain_zoo/src", "discrete_z13"):
    value = str(NF / relative)
    if value not in sys.path:
        sys.path.insert(0, value)

DISCRETE_CACHE = NF / "discrete_z13" / "cache"


def cache_dir() -> Path:
    configured = os.environ.get("LIU_CACHE")
    if not configured:
        raise SystemExit(
            "LIU_CACHE is required for training; point it to at least 5 GB of scratch "
            "(15 GB recommended for the 10x runs)"
        )
    path = Path(configured).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def use_local_images() -> None:
    """Point the legacy deterministic image loader at an explicit ImageNette root."""
    root = os.environ.get("IMAGENETTE_ROOT")
    if root:
        import run_all

        run_all.ROOT = str(Path(root).expanduser().resolve())

