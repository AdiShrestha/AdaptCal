"""Per-task build: selection, rendering, corruption, duplicate audit, writing and manifest entries."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from adaptcal_data import corrupt, dedup, selection, write
from adaptcal_data.datasets import TASKS, Task
from adaptcal_data.npz_stream import iter_rows, member_shape, read_small
from adaptcal_data.render import render

SPLITS = ("train", "val", "test")


def uid(split: str, i: int) -> str:
    return f"{split}-{i:06d}"


def sha256_file(path: str) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(16 * 1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def load_labels(npz: str, task: Task) -> dict[str, np.ndarray]:
    labels = {}
    for s in SPLITS:
        raw = read_small(npz, f"{s}_labels")
        n = task.n_samples[s]
        if raw.shape not in {(n,), (n, 1)} or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"{task.flag} {s}_labels: expected {n} integer labels, got {raw.shape} {raw.dtype}")
        y = raw.reshape(-1)
        if y.min() < 0 or y.max() >= task.n_classes:
            raise ValueError(f"{task.flag} {s}: labels outside 0..{task.n_classes - 1}")
        shape, dtype = member_shape(npz, f"{s}_images")
        want = (task.n_samples[s], 224, 224, 3) if task.rgb else (task.n_samples[s], 224, 224)
        if shape != want or dtype != np.uint8:
            raise ValueError(f"{task.flag} {s}_images: {shape} {dtype}, expected {want} uint8")
        labels[s] = y.astype(np.int64)
    return labels


def corrupted_versions(task: Task, base: np.ndarray, imgs224: dict[int, np.ndarray],
                       names: list[str]) -> dict[int, list[tuple[str, int, np.ndarray]]]:
    """For each base image, the five corrupted 64 px renderings ``(corruption, severity, pixels)``."""
    rot = selection.rotation(task.flag, base, names)
    out = {}
    for i in base.tolist():
        vers = []
        for k, cname in enumerate(rot[i], start=1):
            seed = selection.call_seed(task.flag, i, cname, k)
            vers.append((cname, k, render(corrupt.apply(task.corruption_flag, imgs224[i], cname, k, seed))))
        out[i] = vers
    return out


def evaluation_rows(task, official_split, base, alloc, labels, clean64, versions) -> list[write.Row]:
    rows = []
    for i in base.tolist():
        u = uid(official_split, i)
        y = int(labels[official_split][i])
        rows.append(write.Row(u, "test", official_split, i, y, "none", 0, alloc, clean64[(official_split, i)]))
        for cname, k, px in versions[i]:
            rows.append(write.Row(u, "test", official_split, i, y, cname, k, alloc, px))
    return rows


def dev_rows(official_split, idx, split, alloc, labels, store) -> list[write.Row]:
    return [write.Row(uid(official_split, i), split, official_split, i, int(labels[official_split][i]), "none", 0,
                      alloc, store[(official_split, i)]) for i in idx.tolist()]


def write_artifact(out: str, stem: str, rows: list[write.Row], task: Task) -> dict:
    rows = write.sort_rows(rows)
    table = write.build_table(rows, task.n_channels)
    pq_path = os.path.join(out, f"{stem}.parquet")
    meta_path = os.path.join(out, f"{stem}_rowmeta.csv")
    write.write_parquet(table, pq_path)
    write.write_bytes(write.rowmeta_bytes(rows), meta_path)
    counts: dict[str, dict[str, int]] = {}
    for r in rows:
        counts.setdefault(r.split, {}).setdefault(str(r.label), 0)
        counts[r.split][str(r.label)] += 1
    for s in counts:
        counts[s] = dict(sorted(counts[s].items(), key=lambda kv: int(kv[0])))
    px = np.stack([r.pixels.reshape(-1) for r in rows])
    is_dev = np.array([r.split != "test" for r in rows])
    is_clean_eval = np.array([r.split == "test" and r.severity == 0 for r in rows])
    near = {
        "all_versions": dedup.near_duplicate_rates(px[is_dev], px[~is_dev]),
        "clean_only": dedup.near_duplicate_rates(px[is_dev], px[is_clean_eval]),
    }
    return {
        "parquet": {"name": os.path.basename(pq_path), "sha256": sha256_file(pq_path),
                    "bytes": os.path.getsize(pq_path), "rows": table.num_rows, "columns": table.num_columns,
                    "created_by": pq.ParquetFile(pq_path).metadata.created_by},
        "rowmeta": {"name": os.path.basename(meta_path), "sha256": sha256_file(meta_path),
                    "bytes": os.path.getsize(meta_path)},
        "counts": counts,
        "near_duplicates": near,
    }


def prior_brier(fit_labels: np.ndarray, eval_labels: np.ndarray, k: int) -> dict:
    """Multi-category Brier score of the constant fit-prior prediction."""
    pi = np.bincount(fit_labels, minlength=k) / len(fit_labels)
    onehot = np.eye(k)[eval_labels]
    return {"expected_under_fit_prior": float(1 - np.sum(pi**2)),
            "on_half_a": float(np.mean(np.sum((pi[None, :] - onehot) ** 2, axis=1)))}


def derma_provenance(task: Task, npz: str, metadata: str) -> tuple[dict, dict]:
    """Validate the archive structure and publisher metadata before accessing image rows."""
    from adaptcal_data import derma

    derma.verify_arrays(Path(npz), task.n_samples)
    labels = load_labels(npz, task)
    return labels, derma.verify_metadata(Path(metadata), labels)


def build_task(task: Task, npz: str, out: str, log=print, *, metadata_csv: str | None = None) -> dict:
    """Build every artefact for one task; returns its manifest entry without input digests."""
    flag, k = task.flag, task.n_classes
    provenance = {}
    if flag == TASKS["derma"].flag:
        if metadata_csv is None:
            raise ValueError("corrected DermaMNIST requires its publisher CSV")
        labels, provenance["publisher_metadata"] = derma_provenance(task, npz, metadata_csv)
    else:
        labels = load_labels(npz, task)
    os.makedirs(out, exist_ok=True)
    fit = selection.take("fit", flag, np.arange(len(labels["train"])), labels["train"], k, selection.FIT_N, "fit")
    sel = selection.take("sel", flag, np.arange(len(labels["val"])), labels["val"], k, selection.SEL_N, "sel")
    keep_train = None if flag == "bloodmnist" else set(fit.tolist())  # rehearsal draws from the rest of train
    keep_val = set(sel.tolist())

    # Pass 1: render and hash every image; keep 64 px renderings that may be written.
    hashes: dict[tuple[str, int], str] = {}
    store: dict[tuple[str, int], np.ndarray] = {}
    for s in SPLITS:
        log(f"  {flag}: rendering {s} ({task.n_samples[s]} images)")
        for i, img in iter_rows(npz, f"{s}_images"):
            px = render(img)
            hashes[(s, i)] = dedup.image_hash(px)
            if s == "test" or (s == "train" and (keep_train is None or i in keep_train)) or (s == "val" and i in keep_val):
                store[(s, i)] = px
    groups = dedup.duplicate_groups(hashes)
    bad = dedup.ineligible(groups)
    eligible_test = np.array([i for i in range(task.n_samples["test"]) if ("test", i) not in bad], dtype=np.int64)
    half_a, half_b = selection.test_halves(flag, eligible_test, labels["test"], k)

    s0 = None
    if flag == "bloodmnist":
        pool = np.array([i for i in range(task.n_samples["train"]) if i not in set(fit.tolist())
                         and ("train", i) not in bad], dtype=np.int64)
        s0 = selection.rehearsal(flag, pool, labels["train"], k)

    names = corrupt.corruption_names(task.corruption_flag)
    log(f"  {flag}: corrupting {len(half_a) + len(half_b)} test images")
    test224 = dict(iter_rows(npz, "test_images", np.concatenate([half_a, half_b])))
    artifacts = {}
    common = dev_rows("train", fit, "train", "fit", labels, store) + dev_rows("val", sel, "val", "sel", labels, store)
    for name, half, alloc in (("s1", half_a, "test_a"), ("b", half_b, "test_b")):
        versions = corrupted_versions(task, half, test224, names)
        rows = common + evaluation_rows(task, "test", half, alloc, labels, store, versions)
        artifacts[name] = write_artifact(out, f"adaptcal_{flag}_64_{name}", rows, task)
    del test224
    if s0 is not None:
        log(f"  {flag}: corrupting {len(s0['s0test'])} rehearsal test images")
        tr224 = dict(iter_rows(npz, "train_images", s0["s0test"]))
        ver_s0 = corrupted_versions(task, s0["s0test"], tr224, names)
        rows = (dev_rows("train", s0["s0fit"], "train", "s0fit", labels, store)
                + dev_rows("train", s0["s0sel"], "val", "s0sel", labels, store)
                + evaluation_rows(task, "train", s0["s0test"], "s0test", labels, store, ver_s0))
        artifacts["s0"] = write_artifact(out, f"adaptcal_{flag}_64_s0", rows, task)

    alloc_rows = [("train", fit, "fit"), ("val", sel, "sel"), ("test", half_a, "test_a"), ("test", half_b, "test_b")]
    if s0 is not None:
        alloc_rows += [("train", s0[t], t) for t in ("s0fit", "s0sel", "s0test")]
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(("flag", "official_split", "official_index", "allocation"))
    for split, idx, alloc in alloc_rows:
        for i in idx.tolist():
            w.writerow((flag, split, i, alloc))
    alloc_path = os.path.join(out, f"adaptcal_{flag}_allocation.csv")
    write.write_bytes(buf.getvalue().encode(), alloc_path)

    excluded_test = sorted(i for (s, i) in bad if s == "test")
    return {
        **provenance,
        "task_id": task.task_id, "flag": flag, "n_classes": k, "channels": task.n_channels, "license": task.license,
        "labels": list(task.labels), "official_counts": task.n_samples,
        "selection": {"fit": len(fit), "sel": len(sel), "test_a": len(half_a), "test_b": len(half_b),
                      "eligible_test": len(eligible_test),
                      **({t: len(v) for t, v in s0.items()} if s0 else {})},
        "duplicates": {"groups": len(groups), "images_in_groups": len(bad),
                       "by_split": {s: sum(1 for (x, _) in bad if x == s) for s in SPLITS},
                       "excluded_test_images": len(excluded_test),
                       "cross_split_groups": sum(1 for g in groups if len({s for s, _ in g}) > 1)},
        "corruptions": {"dataset": task.corruption_flag, "order": names,
                        "table": corrupt.corruption_table(task.corruption_flag)},
        "prior_brier": prior_brier(labels["train"][fit], labels["test"][half_a], k),
        "allocation": {"name": os.path.basename(alloc_path), "sha256": sha256_file(alloc_path),
                       "bytes": os.path.getsize(alloc_path)},
        "artifacts": artifacts,
    }


def dump_json(obj, path: str) -> None:
    write.write_bytes((json.dumps(obj, indent=2, sort_keys=True) + "\n").encode(), path)
