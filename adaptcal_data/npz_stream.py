"""Streaming access to ``.npy`` members of an ``.npz`` archive without loading whole arrays into memory."""

from __future__ import annotations

import zipfile
from collections.abc import Iterable, Iterator

import numpy as np
from numpy.lib import format as npy_format

CHUNK_BYTES = 64 * 1024 * 1024


def _open_member(zf: zipfile.ZipFile, name: str):
    member = name if name.endswith(".npy") else f"{name}.npy"
    fh = zf.open(member)
    version = npy_format.read_magic(fh)
    if version == (1, 0):
        shape, fortran, dtype = npy_format.read_array_header_1_0(fh)
    elif version == (2, 0):
        shape, fortran, dtype = npy_format.read_array_header_2_0(fh)
    else:
        raise ValueError(f"{member}: unsupported .npy format version {version}")
    if fortran:
        raise ValueError(f"{member}: Fortran-ordered arrays are not supported")
    if dtype.hasobject:
        raise ValueError(f"{member}: object arrays are not supported")
    return fh, tuple(shape), dtype


def member_shape(path: str, name: str) -> tuple[tuple[int, ...], np.dtype]:
    """Shape and dtype of an ``.npz`` member, read from its header only."""
    with zipfile.ZipFile(path) as zf:
        fh, shape, dtype = _open_member(zf, name)
        fh.close()
    return shape, dtype


def read_small(path: str, name: str) -> np.ndarray:
    """Read a whole (small) member, for example a label vector."""
    with zipfile.ZipFile(path) as zf:
        fh, shape, dtype = _open_member(zf, name)
        n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        buf = fh.read(n)
        fh.close()
    if len(buf) != n:
        raise OSError(f"{name}: truncated member ({len(buf)} of {n} bytes)")
    return np.frombuffer(buf, dtype=dtype).reshape(shape).copy()


def iter_rows(path: str, name: str, indices: Iterable[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(index, row)`` along the first axis in ascending order.

    With ``indices`` given, only those rows are yielded (rows are still read sequentially, because compressed members
    cannot be seeked). Memory use is bounded by ``CHUNK_BYTES``.
    """
    with zipfile.ZipFile(path) as zf:
        fh, shape, dtype = _open_member(zf, name)
        n_rows = shape[0]
        row_shape = shape[1:]
        row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
        wanted = None
        if indices is not None:
            wanted = np.unique(np.asarray(list(indices), dtype=np.int64))
            if wanted.size and (wanted[0] < 0 or wanted[-1] >= n_rows):
                raise IndexError(f"{name}: index out of range for {n_rows} rows")
            last = int(wanted[-1]) + 1 if wanted.size else 0
        else:
            last = n_rows
        per_chunk = max(1, CHUNK_BYTES // max(row_bytes, 1))
        start = 0
        pos = 0
        while start < last:
            count = min(per_chunk, last - start)
            buf = fh.read(count * row_bytes)
            if len(buf) != count * row_bytes:
                raise OSError(f"{name}: truncated member at row {start}")
            block = np.frombuffer(buf, dtype=dtype).reshape((count, *row_shape))
            if wanted is None:
                for r in range(count):
                    yield start + r, block[r].copy()
            else:
                while pos < wanted.size and wanted[pos] < start + count:
                    i = int(wanted[pos])
                    yield i, block[i - start].copy()
                    pos += 1
            start += count
        fh.close()
