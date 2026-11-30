"""Calls into the MedMNIST-C corruption API (PROTOCOL §4), used exactly as published.

Importing this module fixes single-threaded execution of every library the API calls into. The environment variables
must be set before ImageMagick (via Wand), torch or OpenCV are first imported.
"""

from __future__ import annotations

import os

os.environ["MAGICK_THREAD_LIMIT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def _magick_home() -> None:
    """Point the ImageMagick binding at the package-manager installation when it is not on the default path."""
    if os.environ.get("MAGICK_HOME"):
        return
    import shutil
    import subprocess

    if shutil.which("brew"):
        prefix = subprocess.run(["brew", "--prefix", "imagemagick"], capture_output=True, text=True).stdout.strip()
        if prefix and os.path.isdir(prefix):
            os.environ["MAGICK_HOME"] = prefix


_magick_home()

import random  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

torch.set_num_threads(1)
cv2.setNumThreads(0)

from medmnistc.corruptions.registry import CORRUPTIONS_DS, DATASET_RGB  # noqa: E402


def corruption_names(flag: str) -> list[str]:
    """The task's ordered corruption list, as defined by the API."""
    return list(CORRUPTIONS_DS[flag].keys())


def corruption_table(flag: str) -> dict[str, list]:
    """Corruption name -> severity parameters (as JSON-friendly lists), copied from the API."""
    out = {}
    for name, c in CORRUPTIONS_DS[flag].items():
        out[name] = {"class": type(c).__name__, "severity_params": _jsonable(c.severity_params)}
    return out


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return [float(v) for v in x.tolist()]
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def seed_all(corruptor, seed: int) -> None:
    """Seed every random source the API uses (NumPy global and generator, Python ``random``, torch)."""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    corruptor.rng = np.random.default_rng(seed)


def apply(flag: str, img224: np.ndarray, corruption: str, k: int, seed: int) -> np.ndarray:
    """Corrupt one 224 px uint8 image at protocol severity ``k`` (1..5), mirroring the API's reference generator."""
    if not 1 <= k <= 5:
        raise ValueError(f"severity must be 1..5, got {k}")
    corruptor = CORRUPTIONS_DS[flag][corruption]
    seed_all(corruptor, seed)
    img = Image.fromarray(img224).convert("RGB")
    out = corruptor.apply(img, k - 1)
    if not DATASET_RGB[flag]:
        out = Image.fromarray(out).convert("L")
    arr = np.array(out)
    if arr.dtype != np.uint8:
        raise TypeError(f"{flag}/{corruption}/{k}: corruption returned {arr.dtype}")
    expected = img224.shape if DATASET_RGB[flag] else img224.shape[:2]
    if arr.shape != expected:
        raise ValueError(f"{flag}/{corruption}/{k}: shape {arr.shape} != {expected}")
    return arr
