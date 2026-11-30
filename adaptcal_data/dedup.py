"""Exact-duplicate eligibility and near-duplicate rates (PROTOCOL §6)."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

RESOLUTIONS = (0.0, 1e-6, 1e-3)


def image_hash(img64: np.ndarray) -> str:
    """SHA-256 of a rendered image's uint8 bytes."""
    return hashlib.sha256(np.ascontiguousarray(img64, dtype=np.uint8).tobytes()).hexdigest()


def duplicate_groups(hashes: dict[tuple[str, int], str]) -> list[list[tuple[str, int]]]:
    """Groups of (split, index) keys whose renderings are byte-identical (groups of size ≥ 2 only)."""
    by_hash: dict[str, list] = defaultdict(list)
    for key, digest in hashes.items():
        by_hash[digest].append(key)
    return sorted(sorted(g) for g in by_hash.values() if len(g) > 1)


def ineligible(groups: list[list[tuple[str, int]]]) -> set[tuple[str, int]]:
    """Every member of a duplicate group is ineligible for evaluation allocations."""
    return {key for g in groups for key in g}


def row_hashes(matrix: np.ndarray, scales: np.ndarray, resolution: float) -> np.ndarray:
    """64-bit row hashes after rounding each column to ``resolution`` scale units (exact values at resolution 0)."""
    x = np.asarray(matrix, dtype=np.float64)
    if resolution > 0:
        x = np.round(x / (np.asarray(scales, dtype=np.float64) * resolution))
    x = np.where(x == 0, 0.0, x)
    hsh = np.full(len(x), np.uint64(0x243F6A8885A308D3))
    with np.errstate(over="ignore"):
        for j in range(x.shape[1]):
            hsh ^= np.ascontiguousarray(x[:, j]).view(np.uint64) + np.uint64(j + 1) * np.uint64(0x9E3779B97F4A7C15)
            hsh *= np.uint64(0xBF58476D1CE4E5B9)
            hsh ^= hsh >> np.uint64(31)
    return hsh


def near_duplicate_rates(reference: np.ndarray, evaluation: np.ndarray) -> dict[str, float]:
    """Share of evaluation rows whose quantised vector also occurs among the reference rows, per resolution."""
    q1, q3 = np.percentile(np.asarray(reference, dtype=np.float64), [25, 75], axis=0)
    scales = np.where(q3 - q1 > 0, q3 - q1, 1.0)
    out = {}
    for r in RESOLUTIONS:
        ref = np.unique(row_hashes(reference, scales, r))
        out[f"{r:g}"] = float(np.isin(row_hashes(evaluation, scales, r), ref).mean()) if len(evaluation) else 0.0
    return out
