"""Fidelity check against the officially released corrupted test sets (PROTOCOL §4).

For each corruption, the mean absolute pixel difference between corrupted and clean 224 px test images is computed for
the released reference set and for this package's calls into the same API; they must agree within ±10 %.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile

import numpy as np

from adaptcal_data import corrupt, download, selection
from adaptcal_data.datasets import Task
from adaptcal_data.npz_stream import iter_rows, read_small

REFERENCE_URL = "https://zenodo.org/records/11471504/files/{flag}.zip?download=1"
REFERENCE_MD5 = {"retinamnist": "80a2fa4c9b7fa2176606be825dfdef6e", "breastmnist": "c755e51825c074706524ea6b2c77a10b"}
TOLERANCE = 0.10

# BreastMNIST is outside the task suite; it is used only to check the corruption API on a second small grey dataset.
BREAST = Task("breast", "breastmnist", 1, {"train": 546, "val": 78, "test": 156}, "CC BY 4.0",
              "b56378a6eefa9fed602bb16d192d4c8b", ("malignant", "normal, benign"))


def _reference(flag: str, cache: str) -> tuple[str, dict]:
    ref = Task(f"{flag}-c", flag, 0, {}, "CC BY 4.0", REFERENCE_MD5[flag], ())
    path = os.path.join(cache, f"{flag}_c_reference.zip")
    if not os.path.exists(path):
        part_task = _UrlTask(ref, REFERENCE_URL.format(flag=flag), os.path.basename(path))
        download.ensure_input(part_task, cache)
    d = download.digests(path)
    if d["md5"] != REFERENCE_MD5[flag]:
        raise download.ChecksumError(f"{path}: MD5 mismatch")
    return path, {"url": REFERENCE_URL.format(flag=flag), "publisher_md5": REFERENCE_MD5[flag], **d}


class _UrlTask:
    """Adapter so the reference archive reuses the resumable, checksummed downloader."""

    def __init__(self, task: Task, url: str, file_name: str) -> None:
        self.url_224, self.file_name, self.md5_224 = url, file_name, task.md5_224


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def check(task: Task, cache: str, log=print) -> dict:
    """Run the fidelity comparison for one dataset; returns per-corruption results."""
    clean_in = download.ensure_input(task, cache)
    npz = os.path.join(cache, task.file_name)
    ref_zip, ref_in = _reference(task.flag, cache)
    clean = dict(iter_rows(npz, "test_images"))
    n = len(clean)
    api = corrupt.corruption_names(task.flag)
    results, ref_names = {}, []
    with zipfile.ZipFile(ref_zip) as zf, tempfile.TemporaryDirectory() as tmp:
        members = sorted(m for m in zf.namelist() if m.endswith(".npz"))
        ref_names = [os.path.basename(m)[:-4] for m in members]
        for m in members:
            name = os.path.basename(m)[:-4]
            if name not in api:
                continue
            if shutil.disk_usage(tmp).free - zf.getinfo(m).file_size < download.FREE_FLOOR:
                raise OSError(f"extracting {m} would leave less than 20 GiB free")
            local = zf.extract(m, tmp)
            labels = read_small(local, "test_labels")
            if len(labels) != 5 * n:
                raise ValueError(f"{m}: expected {5 * n} images, found {len(labels)}")
            ref_mad = np.zeros(5)
            for j, img in iter_rows(local, "test_images"):
                k, i = divmod(j, n)
                ref_mad[k] += _mad(img, clean[i]) / n
            os.remove(local)
            ours = np.zeros(5)
            for k in range(1, 6):
                for i in range(n):
                    out = corrupt.apply(task.flag, clean[i], name, k, selection.call_seed(task.flag, i, name, k))
                    ours[k - 1] += _mad(out, clean[i]) / n
            rel = float(ours.mean() / ref_mad.mean() - 1) if ref_mad.mean() > 0 else float("nan")
            results[name] = {"reference_mad": ref_mad.tolist(), "package_mad": ours.tolist(),
                             "relative_difference": rel, "passed": bool(abs(rel) <= TOLERANCE)}
            log(f"  {task.flag} {name}: ref {ref_mad.mean():.3f} ours {ours.mean():.3f} rel {rel:+.3%}")
    return {
        "dataset": task.flag, "clean_input": clean_in, "reference": ref_in, "tolerance": TOLERANCE,
        "corruption_sets_identical": sorted(ref_names) == sorted(api),
        "reference_corruptions": ref_names, "api_corruptions": api, "parameters": corrupt.corruption_table(task.flag),
        "results": results, "passed": all(r["passed"] for r in results.values()) and sorted(ref_names) == sorted(api),
    }
