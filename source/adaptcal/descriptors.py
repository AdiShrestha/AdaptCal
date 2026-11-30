"""Per-image descriptors in pure NumPy (PROTOCOL §14).

Every value depends only on the image it describes: no statistics across images and no randomness. Loops run per image
so that a row's values never depend on which other rows are in the batch.
"""

from __future__ import annotations

import numpy as np

MOMENTS = ("mean", "std", "skew", "kurt", "p05", "p25", "p50", "p75", "p95")
GLCM_LEVELS = 8
GLCM_DISTANCES = (1, 2)
GLCM_ANGLES = ((0, "000", 0, 1), (45, "045", -1, 1), (90, "090", -1, 0), (135, "135", -1, -1))
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")
LBP_OFFSETS = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
GRAD_MAX = 1443.0


def _hist(values: np.ndarray, bins: int, lo: float, hi: float) -> np.ndarray:
    edges = np.linspace(lo, hi, bins + 1)
    return np.histogram(values.ravel(), bins=edges)[0].astype(np.float64) / values.size


def moments(x: np.ndarray) -> np.ndarray:
    """Mean, std, skewness, kurtosis (non-excess) and 5/25/50/75/95th percentiles of one channel."""
    v = x.ravel().astype(np.float64)
    m, s = v.mean(), v.std()
    z = (v - m) / s if s > 0 else np.zeros_like(v)
    return np.concatenate([[m, s, (z**3).mean(), (z**4).mean()], np.percentile(v, [5, 25, 50, 75, 95])])


def sobel_magnitude(g: np.ndarray) -> np.ndarray:
    p = np.pad(g, 1, mode="edge")
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 2 + (p[:-2, 2:] - p[:-2, :-2]) + (p[2:, 2:] - p[2:, :-2])
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 2 + (p[2:, :-2] - p[:-2, :-2]) + (p[2:, 2:] - p[:-2, 2:])
    return np.hypot(gx, gy)


def lbp_histogram(g: np.ndarray) -> np.ndarray:
    """Uniform LBP (8 neighbours, radius 1): codes 0..8 for uniform patterns, 9 for the rest; normalised counts."""
    h, w = g.shape
    p = np.pad(g, 1, mode="edge")
    bits = np.stack([p[i:i + h, j:j + w] >= g for i, j in LBP_OFFSETS], axis=-1).astype(np.int64)
    transitions = np.abs(np.diff(np.concatenate([bits, bits[..., :1]], axis=-1), axis=-1)).sum(-1)
    code = np.where(transitions <= 2, bits.sum(-1), 9)
    return np.bincount(code.ravel(), minlength=10).astype(np.float64) / code.size


def glcm(q: np.ndarray, dr: int, dc: int, levels: int = GLCM_LEVELS) -> np.ndarray:
    """Symmetric, normalised grey-level co-occurrence matrix for offset (dr, dc) on a quantised image."""
    h, w = q.shape
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    a = q[r0:r1, c0:c1]
    b = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    m = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    m = m + m.T
    total = m.sum()
    return m / total if total > 0 else m


def glcm_props(p: np.ndarray) -> np.ndarray:
    """Contrast, homogeneity, energy (sqrt of ASM) and correlation (1 when a marginal std is 0)."""
    n = p.shape[0]
    i, j = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64), indexing="ij")
    contrast = float((p * (i - j) ** 2).sum())
    homogeneity = float((p / (1.0 + (i - j) ** 2)).sum())
    energy = float(np.sqrt((p**2).sum()))
    mu_i, mu_j = float((i * p).sum()), float((j * p).sum())
    sd_i = float(np.sqrt((p * (i - mu_i) ** 2).sum()))
    sd_j = float(np.sqrt((p * (j - mu_j) ** 2).sum()))
    if sd_i > 0 and sd_j > 0:
        correlation = float((p * (i - mu_i) * (j - mu_j)).sum() / (sd_i * sd_j))
    else:
        correlation = 1.0
    return np.array([contrast, homogeneity, energy, correlation])


def names(channels: int) -> list[str]:
    out = []
    for k in range(channels):
        out += [f"mom{k}_{t}" for t in MOMENTS]
        out += [f"hist{k}_{b:02d}" for b in range(16)]
    out += [f"grad_{b:02d}" for b in range(12)]
    out += [f"lbp_{b}" for b in range(10)]
    for d in GLCM_DISTANCES:
        for _, tag, _, _ in GLCM_ANGLES:
            out += [f"glcm_d{d}_a{tag}_{prop}" for prop in GLCM_PROPS]
    if channels == 3:
        out += ["chroma_r", "chroma_g", "chroma_b"]
    return out


def describe(img: np.ndarray) -> np.ndarray:
    """Descriptor vector of one (H, W, C) uint8 image."""
    x = img.astype(np.float64)
    c = x.shape[2]
    parts = []
    for k in range(c):
        parts.append(moments(x[..., k]))
        parts.append(_hist(x[..., k], 16, 0.0, 256.0))
    gray = x.mean(axis=2)
    parts.append(_hist(sobel_magnitude(gray), 12, 0.0, GRAD_MAX))
    parts.append(lbp_histogram(gray))
    q = np.minimum(np.floor(gray / 32.0), GLCM_LEVELS - 1).astype(np.int64)
    for d in GLCM_DISTANCES:
        for _, _, dr, dc in GLCM_ANGLES:
            parts.append(glcm_props(glcm(q, dr * d, dc * d)))
    if c == 3:
        tot = x.sum(axis=2)
        safe = np.where(tot > 0, tot, 1.0)
        parts.append(np.array([float(np.where(tot > 0, x[..., k] / safe, 1.0 / 3.0).mean()) for k in range(3)]))
    return np.concatenate(parts)


def descriptors(imgs: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(N, H, W, C) uint8 -> (N, D) float64 descriptors and their names (without the ``hc_`` prefix)."""
    n, _, _, c = imgs.shape
    cols = names(c)
    out = np.empty((n, len(cols)), dtype=np.float64)
    for r in range(n):
        out[r] = describe(imgs[r])
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("non-finite descriptor")
    return out, cols
