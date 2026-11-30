"""Deterministic Parquet and side-car writers (PROTOCOL §5)."""

from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROWMETA_FIELDS = ("row", "image_uid", "split", "official_split", "official_index", "label", "corruption", "severity",
                  "allocation")
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


@dataclass
class Row:
    """One output row: a 64 px image and its metadata."""

    image_uid: str
    split: str
    official_split: str
    official_index: int
    label: int
    corruption: str
    severity: int
    allocation: str
    pixels: np.ndarray


def pixel_columns(channels: int, size: int = 64) -> list[str]:
    """``px_r{RR}_c{CC}_k{C}`` in row-major, then channel order."""
    return [f"px_r{r:02d}_c{c:02d}_k{k}" for r in range(size) for c in range(size) for k in range(channels)]


def sort_rows(rows: list[Row]) -> list[Row]:
    """Train, val, test; ascending ``image_uid`` within a split; then severity."""
    return sorted(rows, key=lambda r: (SPLIT_ORDER[r.split], r.image_uid, r.severity))


def build_table(rows: list[Row], channels: int) -> pa.Table:
    """Arrow table with exactly ``image_uid``, ``split``, ``label`` and the pixel columns."""
    names = pixel_columns(channels)
    pix = np.stack([np.asarray(r.pixels, dtype=np.uint8).reshape(-1) for r in rows])
    if pix.shape[1] != len(names):
        raise ValueError(f"pixel width {pix.shape[1]} != {len(names)} columns")
    arrays = [
        pa.array([r.image_uid for r in rows], type=pa.string()),
        pa.array([r.split for r in rows], type=pa.string()),
        pa.array([r.label for r in rows], type=pa.int64()),
    ]
    arrays += [pa.array(np.ascontiguousarray(pix[:, j]), type=pa.uint8()) for j in range(pix.shape[1])]
    return pa.Table.from_arrays(arrays, names=["image_uid", "split", "label", *names])


def write_parquet(table: pa.Table, path: str) -> None:
    """Write with the fixed settings, atomically."""
    tmp = f"{path}.tmp"
    pq.write_table(table, tmp, compression="zstd", compression_level=9, row_group_size=1024, use_dictionary=False,
                   write_statistics=False)
    os.replace(tmp, path)


def rowmeta_bytes(rows: list[Row]) -> bytes:
    """Side-car CSV (UTF-8, ``\\n``) with a 1-based ``row`` aligned to the Parquet row order."""
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(ROWMETA_FIELDS)
    for n, r in enumerate(rows, start=1):
        w.writerow([n, r.image_uid, r.split, r.official_split, r.official_index, r.label, r.corruption, r.severity,
                    r.allocation])
    return buf.getvalue().encode("utf-8")


def write_bytes(data: bytes, path: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
