"""Row-local featurizer: pixels (minus pixels constant on a task's training rows) plus per-image descriptors.

Usage: python featurize.py <input.parquet> <out_dir> [<dataset_id>]
Input columns: ``record_id`` and ``px_r{RR}_c{CC}_k{C}`` only. Output: ``<out_dir>/features.parquet`` with ``record_id``
followed by float64 features in a fixed order.
"""

from __future__ import annotations

import os
import re
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from adaptcal.descriptors import descriptors

PIXEL = re.compile(r"^px_r(\d{2})_c(\d{2})_k(\d)$")
SIZE = 64

# Features constant on each task's training rows (computed from the training rows of the built artefacts).
DROP: dict[str, tuple[str, ...]] = {
    "path": (
        "hc_grad_08",
        "hc_grad_09",
        "hc_grad_10",
        "hc_grad_11",
    ),
    "derma": (
        "hc_grad_06",
        "hc_grad_07",
        "hc_grad_08",
        "hc_grad_09",
        "hc_grad_10",
        "hc_grad_11",
    ),
    "blood": (
        "hc_grad_06",
        "hc_grad_07",
        "hc_grad_08",
        "hc_grad_09",
        "hc_grad_10",
        "hc_grad_11",
        "hc_hist2_00",
        "hc_hist2_01",
        "hc_hist2_02",
        "hc_hist2_03",
        "hc_hist2_04",
    ),
    "retina": (
        "hc_grad_10",
        "hc_grad_11",
    ),
    "oct": (
        "hc_grad_09",
        "hc_grad_10",
        "hc_grad_11",
    ),
    "tissue": (
        "hc_grad_05",
        "hc_grad_06",
        "hc_grad_07",
        "hc_grad_08",
        "hc_grad_09",
        "hc_grad_10",
        "hc_grad_11",
    ),
    "organa": (
        "hc_grad_09",
        "hc_grad_10",
        "hc_grad_11",
    ),
    "blood_s0": (
        "hc_grad_06",
        "hc_grad_07",
        "hc_grad_08",
        "hc_grad_09",
        "hc_grad_10",
        "hc_grad_11",
        "hc_hist2_00",
        "hc_hist2_01",
        "hc_hist2_02",
        "hc_hist2_03",
        "hc_hist2_04",
    ),
}


def pixel_names(channels: int) -> list[str]:
    return [f"px_r{r:02d}_c{c:02d}_k{k}" for r in range(SIZE) for c in range(SIZE) for k in range(channels)]


def featurize(table: pa.Table, dataset_id: str | None) -> pa.Table:
    cols = table.column_names
    if "record_id" not in cols:
        raise ValueError("input lacks record_id")
    px = [c for c in cols if c != "record_id"]
    bad = [c for c in px if not PIXEL.match(c)]
    if bad:
        raise ValueError(f"unexpected input columns: {bad[:5]}")
    channels = 3 if any(c.endswith(("_k1", "_k2")) for c in px) else 1
    expected = pixel_names(channels)
    if sorted(px) != expected:
        raise ValueError(f"expected the {len(expected)} pixel columns of a {channels}-channel 64x64 image")
    if dataset_id is not None and dataset_id not in DROP:
        raise ValueError(f"unknown dataset id {dataset_id!r}")
    drop = set(DROP.get(dataset_id, ()))
    n = table.num_rows
    x = np.empty((n, len(expected)), dtype=np.float64)
    for j, name in enumerate(expected):
        x[:, j] = np.asarray(table.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)
    if not np.all(np.isfinite(x)) or x.min(initial=0) < 0 or x.max(initial=0) > 255 or np.any(x != np.round(x)):
        raise ValueError("pixel values must be integers in [0, 255]")
    imgs = x.astype(np.uint8).reshape(n, SIZE, SIZE, channels)
    d, dnames = descriptors(imgs)
    arrays, out_names = [table.column("record_id")], ["record_id"]
    for j, name in enumerate(expected):
        if name not in drop:
            arrays.append(pa.array(x[:, j], type=pa.float64()))
            out_names.append(name)
    for j, name in enumerate(dnames):
        full = f"hc_{name}"
        if full not in drop:
            arrays.append(pa.array(d[:, j], type=pa.float64()))
            out_names.append(full)
    return pa.Table.from_arrays(arrays, names=out_names)


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        raise SystemExit("usage: featurize.py <input.parquet> <out_dir> [<dataset_id>]")
    inp, out_dir = argv[1], argv[2]
    dataset_id = argv[3] if len(argv) == 4 else None
    result = featurize(pq.read_table(inp), dataset_id)
    tmp = os.path.join(out_dir, ".features.parquet.tmp")
    pq.write_table(result, tmp)
    os.replace(tmp, os.path.join(out_dir, "features.parquet"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
