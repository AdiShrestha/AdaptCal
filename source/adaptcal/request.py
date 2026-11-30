"""Run request parsing, table loading, image reconstruction and output writers."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PIXEL = re.compile(r"^px_r(\d{2})_c(\d{2})_k(\d)$")
SIZE = 64
WEIGHTS_SUFFIX = "dinov2_vits14.safetensors"
REQUIRED = ("stage", "arm", "dataset_id", "seed", "task", "metric", "features", "train", "rows", "config",
            "state_paths", "device", "n_classes", "classes", "out_dir")


class RequestError(ValueError):
    """The request or its tables violate the run contract."""


@dataclass
class Request:
    raw: dict
    stage: str
    arm: str
    dataset_id: str
    seed: int
    features: list[str]
    train_path: str
    rows_path: str
    config: dict
    weights: str
    n_classes: int
    out_dir: str


def parse(path: str, arm: str) -> Request:
    """Load and strictly validate a request file for ``arm``."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise RequestError(f"request lacks {missing}")
    if raw["task"] != "multiclass":
        raise RequestError(f"task must be multiclass, got {raw['task']!r}")
    if raw["arm"] != arm:
        raise RequestError(f"request is for arm {raw['arm']!r}, entry point is {arm!r}")
    if raw["stage"] not in ("pilot", "confirm"):
        raise RequestError(f"unknown stage {raw['stage']!r}")
    k = raw["n_classes"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 3 or len(raw["classes"]) != k:
        raise RequestError("n_classes must be an integer >= 3 equal to len(classes)")
    if isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int):
        raise RequestError("seed must be an integer")
    if raw["device"] != "cpu":
        raise RequestError(f"device must be cpu, got {raw['device']!r}")
    feats = list(raw["features"])
    for f in feats:
        if not (PIXEL.match(f) or f.startswith("hc_")):
            raise RequestError(f"unexpected feature name {f!r}")
    weights = [p for p in raw["state_paths"] if str(p).endswith(WEIGHTS_SUFFIX)]
    if len(weights) != 1 or not os.path.isabs(weights[0]):
        raise RequestError("state_paths must contain exactly one absolute path to the backbone weights")
    if not os.path.isabs(raw["out_dir"]):
        raise RequestError("out_dir must be absolute")
    return Request(raw, raw["stage"], arm, raw["dataset_id"], int(raw["seed"]), feats, raw["train"], raw["rows"],
                   raw["config"], weights[0], k, raw["out_dir"])


def pixel_layout(features: list[str]) -> tuple[list[tuple[str, int]], int]:
    """(column, flat position) for every pixel feature, and the inferred channel count (1 or 3)."""
    parsed = []
    for f in features:
        m = PIXEL.match(f)
        if m:
            r, c, ch = (int(g) for g in m.groups())
            if r >= SIZE or c >= SIZE or ch > 2:
                raise RequestError(f"pixel feature out of range: {f}")
            parsed.append((f, r, c, ch))
    if not parsed:
        raise RequestError("no pixel features")
    channels = 3 if any(ch > 0 for *_, ch in parsed) else 1
    return [(f, (r * SIZE + c) * channels + ch) for f, r, c, ch in parsed], channels


def images(table: pa.Table, layout: list[tuple[str, int]], channels: int) -> np.ndarray:
    """uint8 images (N, 64, 64, C); positions absent from ``layout`` are 0."""
    n = table.num_rows
    flat = np.zeros((n, SIZE * SIZE * channels), dtype=np.uint8)
    for name, pos in layout:
        col = np.asarray(table.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)
        if not np.all(np.isfinite(col)) or np.any(col < 0) or np.any(col > 255) or np.any(col != np.round(col)):
            raise RequestError(f"{name}: pixel values must be integers in [0, 255]")
        flat[:, pos] = col.astype(np.uint8)
    return flat.reshape(n, SIZE, SIZE, channels)


def load_tables(req: Request) -> tuple[np.ndarray, np.ndarray, list, np.ndarray, list, int]:
    """Training images and labels, inference images and their sample ids, and the channel count."""
    layout, channels = pixel_layout(req.features)
    cols = [name for name, _ in layout]
    train = pq.read_table(req.train_path, columns=["sample_id", "target", *cols])
    rows = pq.read_table(req.rows_path, columns=["sample_id", *cols])
    if train.num_rows == 0 or rows.num_rows == 0:
        raise RequestError("empty training or inference table")
    t = np.asarray(train.column("target").to_numpy(zero_copy_only=False), dtype=np.float64)
    if not np.all(np.isfinite(t)) or np.any(t != np.round(t)) or t.min() < 0 or t.max() >= req.n_classes:
        raise RequestError("targets must be class indices in [0, K)")
    y = t.astype(np.int64)
    absent = sorted(set(range(req.n_classes)) - set(y.tolist()))
    if absent:
        raise RequestError(f"classes {absent} are absent from the training table")
    return (images(train, layout, channels), y, train.column("sample_id").to_pylist(), images(rows, layout, channels),
            rows.column("sample_id").to_pylist(), channels)


def validate_probabilities(p: np.ndarray, n_classes: int) -> None:
    if p.ndim != 2 or p.shape[1] != n_classes or p.shape[0] == 0:
        raise ValueError(f"predictions have shape {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("predictions contain NaN or Inf")
    if p.min() < 0 or p.max() > 1:
        raise ValueError("predictions outside [0, 1]")
    if np.max(np.abs(p.sum(axis=1) - 1)) > 1e-9:
        raise ValueError("prediction rows do not sum to 1")
    if p.shape[0] > 1 and not np.ptp(p, axis=0).max() > 0:
        raise ValueError("predictions are constant across rows")


def write_predictions(out_dir: str, sample_ids: list, p: np.ndarray, sample_type: pa.DataType | None = None) -> str:
    """Validate, then atomically write ``predictions.parquet`` (``sample_id, p_0..p_{K-1}``, float64)."""
    p = np.asarray(p, dtype=np.float64)
    validate_probabilities(p, p.shape[1] if p.ndim == 2 else -1)
    if len(sample_ids) != p.shape[0]:
        raise ValueError("sample ids and predictions differ in length")
    arrays = [pa.array(sample_ids, type=sample_type)] + [pa.array(p[:, k], type=pa.float64()) for k in range(p.shape[1])]
    table = pa.Table.from_arrays(arrays, names=["sample_id"] + [f"p_{k}" for k in range(p.shape[1])])
    final = os.path.join(out_dir, "predictions.parquet")
    tmp = os.path.join(out_dir, ".predictions.parquet.tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, final)
    return final


def write_json(out_dir: str, name: str, obj: dict) -> None:
    def clean(o):
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list | tuple):
            return [clean(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        return o

    tmp = os.path.join(out_dir, f".{name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(clean(obj), fh, indent=2, sort_keys=True)
    os.replace(tmp, os.path.join(out_dir, name))
