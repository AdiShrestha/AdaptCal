"""Canonical build records and payload verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from adaptcal_data import __version__, build, datasets, write


def new(environment: dict) -> dict:
    return {
        "package": "adaptcal_data",
        "version": __version__,
        "environment": environment,
        "tasks": {},
        "fidelity": {},
        "notes": {
            "impulse_noise": "The corruption object's generator is set per call from the per-call seed, so every image "
                             "receives its own reproducible salt-and-pepper mask.",
            "severity_index": "Protocol severity k = 1..5 is passed to the corruption API as index k - 1.",
            "rotation": "Evaluation ranks are computed independently in each allocation.",
        },
    }


def canonical_bytes(record: dict) -> bytes:
    return (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write_record(out: Path, record: dict) -> None:
    flags = [task.flag for task in datasets.TASKS.values() if task.flag in record["tasks"]]
    header = b"flag,official_split,official_index,allocation\n"
    parts = [header]
    for flag in flags:
        path = out / record["tasks"][flag]["allocation"]["name"]
        data = path.read_bytes()
        if not data.startswith(header):
            raise ValueError(f"{path}: unexpected allocation header")
        parts.append(data[len(header):])
    name = "adaptcal_allocation.csv"
    data = b"".join(parts)
    write.write_bytes(data, out / name)
    record["allocation_table"] = {"name": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                                  "tasks": flags}
    write.write_bytes(canonical_bytes(record), out / "MANIFEST.json")


def verify_files(out: Path, record: dict, flags: list[str], *, combined: bool) -> None:
    files = [record["allocation_table"]] if combined else []
    for flag in flags:
        entry = record["tasks"][flag]
        files.append(entry["allocation"])
        for artifact in entry["artifacts"].values():
            files.extend((artifact["parquet"], artifact["rowmeta"]))
    for metadata in files:
        name = metadata["name"]
        if Path(name).name != name:
            raise ValueError(f"invalid manifest filename: {name}")
        path = out / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != metadata["bytes"] \
                or build.sha256_file(path) != metadata["sha256"]:
            raise ValueError(f"{path}: missing or altered")


def compare(expected: dict, rebuilt: dict, flags: list[str], *, full: bool) -> None:
    missing = object()
    for flag in flags:
        a, b = expected["tasks"][flag], rebuilt["tasks"][flag]
        different = sorted(k for k in a.keys() | b.keys() if a.get(k, missing) != b.get(k, missing))
        if different:
            raise ValueError(f"{flag}: rebuilt manifest fields differ: {', '.join(different)}")
    if full and canonical_bytes(expected) != canonical_bytes(rebuilt):
        different = sorted(k for k in expected.keys() | rebuilt.keys() if expected.get(k, missing) != rebuilt.get(k, missing))
        raise ValueError(f"rebuilt manifest differs: {', '.join(different)}")
