"""Command-line entry point for the AdaptCal data package."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from adaptcal_data import __version__, datasets

FIDELITY_TASKS = ("retina", "breast")


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for adaptcal_data."""
    parser = argparse.ArgumentParser(
        prog="python -m adaptcal_data",
        description="Build, verify, and audit deterministic 64x64 MedMNIST+ artefacts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("info", "Display dataset metadata and expected file sizes."),
        ("download", "Download and checksum official 224x224 inputs."),
        ("build", "Build deterministic 64x64 Parquet artefacts, side-cars, and manifest."),
        ("verify", "Rebuild from the official inputs and compare every digest with the manifest."),
        ("audit", "Report duplicate and near-duplicate statistics from the manifest."),
        ("fidelity", "Compare corruption statistics with the officially released corrupted test sets."),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--cache", default="~/adaptcal-data/cache", help="Input download cache directory.")
        sp.add_argument("--out", default="~/adaptcal-data/out", help="Output artefact directory.")
        sp.add_argument("--datasets", nargs="+", default=None, help="Subset of task ids to process.")
        if name == "build":
            sp.add_argument("--second-out", help="Independently build two fresh trees, serially per task, and verify both.")
            sp.add_argument("--release-inputs", action="store_true",
                            help="Remove the input archives after paired verification. Requires --second-out.")
            sp.add_argument("--resume", action="store_true", help="Resume a paired build from verified checkpoints.")
    return parser


def _tasks(names):
    if names is None:
        return list(datasets.TASKS.values())
    tasks = [datasets.get(name) for name in names]
    if datasets.ORIGINAL_DERMA in tasks or len({task.flag for task in tasks}) != len(tasks):
        raise ValueError("use distinct active tasks for panel builds")
    return tasks


def _read_record(out: Path) -> dict:
    return json.loads((out / "MANIFEST.json").read_bytes())


def _log(message: str) -> None:
    print(message, flush=True)


def _inputs(task, cache: Path) -> dict:
    from adaptcal_data import derma, download

    if task != datasets.TASKS["derma"]:
        return {"input": download.ensure_input(task, cache)}
    archive = download.ensure_file(task.file_name, task.url_224, task.md5_224, cache,
                                   sha256=derma.ARCHIVE_SHA256, size_bytes=derma.ARCHIVE_BYTES)
    csv_file = download.ensure_file(derma.METADATA_NAME, derma.METADATA_URL, derma.METADATA_MD5, cache,
                                    sha256=derma.METADATA_SHA256, size_bytes=derma.METADATA_BYTES)
    return {"input": {"name": task.file_name, "license": task.license, **archive},
            "metadata_input": {"name": derma.METADATA_NAME, "license": derma.METADATA_LICENSE, **csv_file}}


def _build_one(task, cache: Path, out: Path, inputs: dict) -> tuple[dict, float]:
    from adaptcal_data import build, download

    # Allow for old files plus all new temporary writes during an update.
    if shutil.disk_usage(out).free < download.FREE_FLOOR + 1024**3:
        raise OSError(f"{out}: need 20 GiB free plus up to 1 GiB of build space")
    metadata = str(cache / inputs["metadata_input"]["name"]) if "metadata_input" in inputs else None
    start = time.monotonic()
    entry = build.build_task(task, str(cache / task.file_name), out, log=_log, metadata_csv=metadata)
    return {**entry, **inputs}, round(time.monotonic() - start, 3)


def _run_fidelity(task, cache):
    from adaptcal_data import fidelity

    result = fidelity.check(task, cache, log=_log)
    if not result["passed"]:
        raise ValueError(f"{task.flag}: fidelity check failed")
    return result


def _fidelity_tasks():
    from adaptcal_data.fidelity import BREAST

    return {"retina": datasets.TASKS["retina"], "breast": BREAST}


def _release(cache: Path, *names: str) -> None:
    for name in names:
        (cache / name).unlink(missing_ok=True)


def _audit_entry(flag: str, entry: dict) -> None:
    _log(f"{flag}: duplicates {entry['duplicates']}")
    for name, art in entry["artifacts"].items():
        _log(f"  {name}: near-duplicates {art['near_duplicates']}")


def cmd_build(args, out: Path) -> int:
    from adaptcal_data import build, environment, manifest, write

    tasks = _tasks(args.datasets)
    full = {t.flag for t in tasks} == {t.flag for t in datasets.TASKS.values()}
    roots = [out]
    if args.second_out:
        second = Path(args.second_out).expanduser().resolve()
        if second == out or second.is_relative_to(out) or out.is_relative_to(second):
            raise ValueError("paired build roots must be distinct, non-overlapping directories")
        roots.append(second)
        for root in roots:
            root.mkdir(parents=True, exist_ok=True)
            if not args.resume and any(root.iterdir()):
                raise ValueError(f"{root}: paired build requires fresh output directories")
    if (args.release_inputs or args.resume) and len(roots) != 2:
        raise ValueError("--release-inputs and --resume require --second-out")

    records = []
    timings = [{} for _ in roots]
    for root in roots:
        env = environment.record()
        record = manifest.new(env)
        if (root / "MANIFEST.json").exists():
            old = _read_record(root)
            roster = {t.flag for t in datasets.TASKS.values()}
            if old.get("version") != record["version"] or not old["tasks"].keys() <= roster:
                raise ValueError("build active panels in a fresh output directory")
            if old["environment"] != env:
                raise ValueError("use the recorded environment when extending the output directory")
            record = old
        records.append(record)

    def checkpoint():
        for root, record, log in zip(roots, records, timings, strict=True):
            manifest.write_record(root, record)
            write.write_bytes(manifest.canonical_bytes(log), root / "BUILD_LOG.json")

    completed = set()
    if args.resume:
        for root, log in zip(roots, timings, strict=True):
            path = root / "BUILD_LOG.json"
            if path.exists():
                log.update(json.loads(path.read_bytes()))
        known = {task.flag for task in tasks}
        if any(record["tasks"].keys() - known for record in records):
            raise ValueError("resume with the original task selection")
        for flag in records[0]["tasks"].keys() & records[1]["tasks"].keys():
            manifest.compare(*records, [flag], full=False)
            for root, record in zip(roots, records, strict=True):
                manifest.verify_files(root, record, [flag], combined=False)
            if full and flag == "retinamnist":
                fidelity_results = [record["fidelity"].get(flag) for record in records]
                if not fidelity_results[0] or fidelity_results[0] != fidelity_results[1]:
                    continue
            task = datasets.get(flag)
            if task.task_id == "derma":
                pins = _inputs(task, args.cache)
                _, evidence = build.derma_provenance(task, str(args.cache / task.file_name),
                                                     str(args.cache / pins["metadata_input"]["name"]))
                entry = records[0]["tasks"][flag]
                if any(entry[key] != value for key, value in pins.items()) or entry["publisher_metadata"] != evidence:
                    raise ValueError("corrected DermaMNIST checkpoint provenance differs from the pinned release")
                if args.release_inputs:
                    _release(args.cache, task.file_name, pins["metadata_input"]["name"])
            completed.add(flag)

    # Reconcile corrected DermaMNIST before publishing any rebuilt panels.
    # Start with the corrected release, then process the smaller archives first.
    build_order = ("derma", "retina", "blood", "organa", "tissue", "oct", "path")
    ordered = sorted(tasks, key=lambda task: build_order.index(task.task_id))
    for task in ordered:
        if task.flag in completed:
            _log(f"[{task.task_id}] verified checkpoint")
            continue
        _log(f"[{task.task_id}] input")
        inputs = _inputs(task, args.cache)
        for root, record, log in zip(roots, records, timings, strict=True):
            _log(f"[{task.task_id}] building in {root}")
            entry, seconds = _build_one(task, args.cache, root, inputs)
            record["tasks"][task.flag] = entry
            log[task.flag] = {"build_seconds": seconds}
            if full and task.task_id == "retina":
                start = time.monotonic()
                record["fidelity"][task.flag] = _run_fidelity(task, args.cache)
                log[task.flag]["fidelity_seconds"] = round(time.monotonic() - start, 3)
        if len(roots) == 2:
            manifest.compare(*records, [task.flag], full=False)
            for root, record in zip(roots, records, strict=True):
                manifest.verify_files(root, record, [task.flag], combined=False)
            if full and task.task_id == "retina":
                if records[0]["fidelity"] != records[1]["fidelity"]:
                    raise ValueError("RetinaMNIST fidelity records differ")
            _audit_entry(task.flag, records[0]["tasks"][task.flag])
            checkpoint()
            if full and task.task_id == "retina":
                if args.release_inputs:
                    _release(args.cache, "retinamnist_c_reference.zip")
            if args.release_inputs:
                _release(args.cache, task.file_name,
                         *([inputs["metadata_input"]["name"]] if "metadata_input" in inputs else []))

    if full:
        breast = _fidelity_tasks()["breast"]
        if not args.resume or not all(breast.flag in record["fidelity"] for record in records):
            for record, log in zip(records, timings, strict=True):
                start = time.monotonic()
                record["fidelity"][breast.flag] = _run_fidelity(breast, args.cache)
                log[breast.flag] = {"fidelity_seconds": round(time.monotonic() - start, 3)}
        if len(roots) == 2:
            if records[0]["fidelity"] != records[1]["fidelity"]:
                raise ValueError("fidelity records differ")
        if args.release_inputs:
            checkpoint()
            _release(args.cache, breast.file_name, "breastmnist_c_reference.zip")

    checkpoint()
    for root, record in zip(roots, records, strict=True):
        manifest.verify_files(root, record, list(record["tasks"]), combined=True)
    if len(roots) == 2:
        _verify_pair(*roots)
    return 0


def _verify_pair(a: Path, b: Path) -> None:
    from adaptcal_data import build, manifest

    records = [_read_record(a), _read_record(b)]
    manifest.compare(*records, list(records[1]["tasks"]), full=True)
    for root, record in zip((a, b), records, strict=True):
        manifest.verify_files(root, record, list(record["tasks"]), combined=True)
    hashes = [build.sha256_file(root / "MANIFEST.json") for root in (a, b)]
    if hashes[0] != hashes[1]:
        raise ValueError("manifest SHA-256 differs between independent builds")
    for root, digest in zip((a, b), hashes, strict=True):
        _log(f"{root}/MANIFEST.json SHA-256 {digest}")


def cmd_verify(args, out: Path) -> int:
    from adaptcal_data import environment, manifest

    expected = _read_record(out)
    rebuilt = manifest.new(environment.record())
    diffs = environment.differences(expected.get("environment", {}), rebuilt["environment"])
    if diffs:
        raise ValueError("environment differences: " + "; ".join(diffs))
    if expected["version"] != rebuilt["version"]:
        raise ValueError("manifest package version differs")
    tasks = _tasks(args.datasets)
    full = args.datasets is None
    flags = [t.flag for t in tasks]
    if full and set(flags) != expected["tasks"].keys():
        raise ValueError("full verification requires the complete active roster; use --datasets for a subset")
    if not full:
        _log("Subset verification covers selected task metadata and payloads only. "
             "Combined allocation, fidelity and complete manifest digest are outside its scope.")
    manifest.verify_files(out, expected, flags, combined=full)
    with tempfile.TemporaryDirectory(prefix="verify_", dir=out.parent) as folder:
        temp = Path(folder)
        for task in sorted(tasks, key=lambda task: task.task_id != "derma"):
            entry, _ = _build_one(task, args.cache, temp, _inputs(task, args.cache))
            rebuilt["tasks"][task.flag] = entry
            manifest.compare(expected, rebuilt, [task.flag], full=False)
            _log(f"{task.flag}: task metadata and payloads match")
        if full:
            for task in _fidelity_tasks().values():
                rebuilt["fidelity"][task.flag] = _run_fidelity(task, args.cache)
            manifest.write_record(temp, rebuilt)
            _verify_pair(out, temp)
    return 0


def cmd_audit(args, out: Path) -> int:
    entries = _read_record(out)["tasks"]
    flags = [task.flag for task in _tasks(args.datasets)] if args.datasets else entries
    for flag in flags:
        _audit_entry(flag, entries[flag])
    return 0


def cmd_fidelity(args, out: Path) -> int:
    from adaptcal_data import environment, manifest, write

    choices = _fidelity_tasks()
    tasks = [choices[name.removesuffix("mnist")] for name in args.datasets or FIDELITY_TASKS]
    record = _read_record(out) if (out / "MANIFEST.json").exists() else manifest.new(environment.record())
    if record.get("version") != __version__:
        raise ValueError("write fidelity results to an output directory for the current manifest version")
    for task in tasks:
        record["fidelity"][task.flag] = _run_fidelity(task, args.cache)
    write.write_bytes(manifest.canonical_bytes(record), out / "MANIFEST.json")
    return 0


def cmd_info(args, out: Path) -> int:
    for t in _tasks(args.datasets):
        print(f"{t.task_id:7s} {t.flag:12s} K={t.n_classes:2d} C={t.n_channels} {t.n_samples} {t.license} {t.url_224}")
    return 0


def cmd_download(args, out: Path) -> int:
    for task in _tasks(args.datasets):
        print(task.task_id, _inputs(task, args.cache))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the adaptcal_data CLI."""
    args = build_parser().parse_args(argv)
    args.cache = Path(args.cache).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    return {"info": cmd_info, "download": cmd_download, "build": cmd_build, "verify": cmd_verify,
            "audit": cmd_audit, "fidelity": cmd_fidelity}[args.command](args, out)


if __name__ == "__main__":
    sys.exit(main())
