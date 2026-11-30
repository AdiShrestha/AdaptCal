"""Hash order, stratified quotas and allocations (PROTOCOL §2)."""

from __future__ import annotations

import hashlib
import math

import numpy as np

FIT_N, SEL_N, TEST_A_MAX, TEST_B_MAX = 1999, 1000, 300, 500
S0_SIZES = (("s0fit", 1999), ("s0sel", 500), ("s0test", 300))


class SelectionError(RuntimeError):
    """Raised when an allocation cannot satisfy the protocol (for example a missing class)."""


def h(tag: str, flag: str, i: int) -> str:
    """``sha256("adaptcal|{tag}|{flag}|{i}")`` as lowercase hex."""
    return hashlib.sha256(f"adaptcal|{tag}|{flag}|{i}".encode()).hexdigest()


def quota(total: int, counts: list[int] | np.ndarray) -> list[int]:
    """Stratified quota with the protocol's rounding and tie-breaking rules."""
    counts = [int(c) for c in counts]
    n = sum(counts)
    if total >= n:
        return counts
    exact = [total * c / n for c in counts]
    q = [min(c, max(1 if c >= 1 else 0, math.floor(e))) for c, e in zip(counts, exact, strict=True)]
    frac = [e - math.floor(e) for e in exact]
    while sum(q) < total:
        cand = [k for k in range(len(q)) if q[k] < counts[k]]
        k = min(cand, key=lambda k: (-frac[k], k))
        q[k] += 1
    while sum(q) > total:
        cand = [k for k in range(len(q)) if q[k] > 1]
        if not cand:
            raise SelectionError(f"quota: cannot give every class an image with a total of {total}")
        k = min(cand, key=lambda k: (frac[k], -k))
        q[k] -= 1
    return q


def ordered_by_class(tag: str, flag: str, indices: np.ndarray, labels: np.ndarray, k: int) -> list[list[int]]:
    """Per class, the given official indices in hash order of ``tag``."""
    out: list[list[int]] = [[] for _ in range(k)]
    for i in indices.tolist():
        out[int(labels[i])].append(i)
    return [sorted(c, key=lambda i: h(tag, flag, i)) for c in out]


def take(tag: str, flag: str, pool: np.ndarray, labels: np.ndarray, k: int, total: int, name: str) -> np.ndarray:
    """Select ``quota(total, ...)`` images per class from ``pool``; every class must be present."""
    by_class = ordered_by_class(tag, flag, pool, labels, k)
    q = quota(total, [len(c) for c in by_class])
    if any(x < 1 for x in q):
        missing = [c for c, x in enumerate(q) if x < 1]
        raise SelectionError(f"{flag} {name}: classes {missing} are absent")
    return np.array(sorted(i for c, x in zip(by_class, q, strict=True) for i in c[:x]), dtype=np.int64)


def test_halves(flag: str, eligible: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Half A (first quota per class in ``test`` hash order) and half B (the next quota per class)."""
    by_class = ordered_by_class("test", flag, eligible, labels, k)
    short = [c for c, idx in enumerate(by_class) if len(idx) < 2]
    if short:
        raise SelectionError(f"{flag}: classes {short} have fewer than two eligible test images")
    n_elig = len(eligible)
    n_a = min(TEST_A_MAX, n_elig // 2)
    qa = quota(n_a, [len(c) for c in by_class])
    rest = [len(c) - x for c, x in zip(by_class, qa, strict=True)]
    n_b = min(TEST_B_MAX, n_elig - n_a)
    qb = quota(n_b, rest)
    if any(x < 1 for x in qa) or any(x < 1 for x in qb):
        raise SelectionError(f"{flag}: a test half would miss a class")
    a = sorted(i for c, x in zip(by_class, qa, strict=True) for i in c[:x])
    b = sorted(i for c, xa, xb in zip(by_class, qa, qb, strict=True) for i in c[xa:xa + xb])
    return np.array(a, dtype=np.int64), np.array(b, dtype=np.int64)


def rehearsal(flag: str, pool: np.ndarray, labels: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Rehearsal slices drawn in order from ``pool`` (official train minus fit minus duplicate-excluded)."""
    out = {}
    remaining = np.asarray(pool, dtype=np.int64)
    for tag, size in S0_SIZES:
        chosen = take(tag, flag, remaining, labels, k, size, tag)
        out[tag] = chosen
        remaining = np.setdiff1d(remaining, chosen)
    return out


def rotation(flag: str, base: np.ndarray, corruptions: list[str]) -> dict[int, list[str]]:
    """For each base image, the corruption used at severities 1..5 (balanced rotation)."""
    order = sorted(base.tolist(), key=lambda i: h("rot", flag, i))
    n_c = len(corruptions)
    return {i: [corruptions[(j + s - 1) % n_c] for s in range(1, 6)] for j, i in enumerate(order)}


def call_seed(flag: str, i: int, corruption: str, k: int) -> int:
    """Per-call seed ``int.from_bytes(sha256(f"{d}|{i}|{corruption}|{k}")[:4], "little")``."""
    return int.from_bytes(hashlib.sha256(f"{flag}|{i}|{corruption}|{k}".encode()).digest()[:4], "little")
