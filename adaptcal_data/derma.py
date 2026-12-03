"""Provenance checks for the published corrected DermaMNIST release."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import numpy as np

from adaptcal_data.npz_stream import member_shape

ARCHIVE_SHA256 = "f8d80f4fac5a0a1f53256e0c337456a8ab8020828a94a9eb8a1eb8ef5d748486"
ARCHIVE_BYTES = 1_131_258_316
METADATA_NAME = "DermaMNIST-C.csv"
METADATA_URL = "https://zenodo.org/records/12739457/files/DermaMNIST-C.csv?download=1"
METADATA_MD5 = "1c54bc9f483e97a9d7dbbde076a45900"
METADATA_SHA256 = "c27194d338986463966e1694d5b49fda933222368f04b316c702ac2e8a0d4f5c"
METADATA_BYTES = 747_941
METADATA_LICENSE = "CC BY 4.0"
NOTEBOOK_REVISION = "ac655ac5a5b93264c57d69d6d520778d915bfc89"
NOTEBOOK_URL = (
    "https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets/blob/"
    f"{NOTEBOOK_REVISION}/DermaMNIST/DermaMNIST_Analysis/CreateNPZfromCSV.ipynb"
)
CLASS_INDEX = {dx: index for index, dx in enumerate(("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"))}


def verify_arrays(archive: Path, counts: dict[str, int]) -> None:
    expected = {f"{split}_{kind}.npy" for split in counts for kind in ("images", "labels")}
    with zipfile.ZipFile(archive) as reader:
        members = reader.namelist()
    if len(members) != len(expected) or set(members) != expected:
        raise ValueError("corrected DermaMNIST archive must contain exactly one image and label array per split")
    for split, count in counts.items():
        for kind, shape in (("images", (count, 224, 224, 3)), ("labels", (count, 1))):
            name = f"{split}_{kind}"
            actual, dtype = member_shape(archive, name)
            if actual != shape or dtype != np.uint8:
                raise ValueError(f"corrected DermaMNIST {name}: expected {shape} uint8, got {actual} {dtype}")


def verify_metadata(path: Path, labels: dict[str, np.ndarray]) -> dict:
    """Check publisher order separately in each split and report only aggregate evidence."""
    images: set[str] = set()
    lesions: dict[str, str] = {}
    ordered: dict[str, list[int]] = {split: [] for split in labels}
    with path.open(encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(fh)
        fields = rows.fieldnames or []
        if len(fields) != len(set(fields)) or not {"image_id", "lesion_id", "dx", "split"} <= set(fields):
            raise ValueError("corrected DermaMNIST metadata lacks unique required columns")
        for row in rows:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("malformed corrected DermaMNIST metadata row")
            split, dx = row["split"], row["dx"]
            image, lesion = row["image_id"].strip(), row["lesion_id"].strip()
            if split not in ordered or dx not in CLASS_INDEX:
                raise ValueError("invalid split or diagnosis in corrected DermaMNIST metadata")
            if not image or image in images or not lesion:
                raise ValueError("corrected DermaMNIST metadata requires unique image IDs and nonempty image and lesion IDs")
            images.add(image)
            if lesions.setdefault(lesion, split) != split:
                raise ValueError("corrected DermaMNIST metadata has a lesion spanning splits")
            ordered[split].append(CLASS_INDEX[dx])

    matched = {}
    for split, actual in labels.items():
        expected = np.asarray(ordered[split], dtype=np.int64)
        if expected.shape != actual.shape:
            raise ValueError(f"corrected DermaMNIST {split}: {len(expected)} metadata rows vs {len(actual)} archive labels")
        mismatch = int(np.count_nonzero(expected != actual))
        if mismatch:
            raise ValueError(f"corrected DermaMNIST {split}: {mismatch} ordered label mismatches")
        matched[split] = len(actual)
    return {
        "image_ids": len(images),
        "lesion_ids": len(lesions),
        "lesion_ids_spanning_splits": 0,
        "matched_labels": matched,
        "class_counts": {s: np.bincount(y, minlength=len(CLASS_INDEX)).tolist() for s, y in labels.items()},
        "class_index": CLASS_INDEX,
        "publisher_notebook_revision": NOTEBOOK_REVISION,
        "publisher_notebook": NOTEBOOK_URL,
    }
