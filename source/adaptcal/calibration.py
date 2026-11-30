"""Temperature scaling in float64 (golden-section search over log T)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

U_LOW, U_HIGH, TOL, MAX_ITER = -3.0, 3.0, 1e-6, 200
INV_PHI = (math.sqrt(5) - 1) / 2


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    s = z - m
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


def softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z))


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    lp = log_softmax(np.asarray(logits, dtype=np.float64) / temperature)
    return float(-lp[np.arange(len(y)), np.asarray(y, dtype=np.int64)].mean())


def golden_section(f: Callable[[float], float], lo: float, hi: float, tol: float = TOL,
                   max_iter: int = MAX_ITER) -> float:
    """Minimiser of a unimodal function on [lo, hi]."""
    a, b = lo, hi
    c, d = b - INV_PHI * (b - a), a + INV_PHI * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if b - a <= tol:
            break
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - INV_PHI * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + INV_PHI * (b - a)
            fd = f(d)
    return (a + b) / 2


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """T minimising hold-out mean NLL of softmax(z / T), with log T in [-3, 3]."""
    u = golden_section(lambda u: nll(logits, y, math.exp(u)), U_LOW, U_HIGH)
    return math.exp(u)
