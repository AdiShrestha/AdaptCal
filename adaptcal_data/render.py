"""The single resampler used for every image (PROTOCOL §3)."""

from __future__ import annotations

import numpy as np
from PIL import Image

SIZE = 64


def render(img: np.ndarray) -> np.ndarray:
    """BOX-resample a uint8 image (H×W grey or H×W×3 RGB) to 64×64, keeping its mode."""
    if img.dtype != np.uint8:
        raise TypeError(f"expected uint8, got {img.dtype}")
    if not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 3)):
        raise ValueError(f"unsupported image shape {img.shape}")
    out = np.asarray(Image.fromarray(img).resize((SIZE, SIZE), resample=Image.Resampling.BOX))
    if out.dtype != np.uint8 or out.shape[:2] != (SIZE, SIZE):
        raise RuntimeError("resampler returned an unexpected array")
    return np.ascontiguousarray(out)
