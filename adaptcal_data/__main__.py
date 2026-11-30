"""Command-line entry point for the AdaptCal data package."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

from adaptcal_data import __version__, datasets

ALL = ("retina", "blood", "derma", "oct", "organa", "tissue", "path")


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
        sp.add_argument("--datasets", nargs="*", default=None, help="Subset of task ids to process.")
    return parser


def _tasks(names):
    return [datasets.get(n) for n in (names or ALL)]


def _manifest_path(out: str) -> str:
    return os.path.join(out, "MANIFEST.json")


def _load_manifest(out: str) -> dict:
    p = _manifest_path(out)
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {"package": "adaptcal_data", "version": __version__, "tasks": {}}


def _write_combined_allocation(out: str, manifest: dict) -> None:
    from adaptcal_data import build, write

    parts = [b"flag,official_split,official_index,allocation\n"]
    for t in ALL:
        flag = datasets.get(t).flag
        if flag not in manifest["tasks"]:
            continue
        with open(os.path.join(out, f"adaptcal_{flag}_allocation.csv"), "rb") as fh:
            parts.append(b"".join(fh.readlines()[1:]))
    path = os.path.join(out, "adaptcal_allocation.csv")
    write.write_bytes(b"".join(parts), path)
    manifest["allocation_table"] = {"name": "adaptcal_allocation.csv", "sha256": build.sha256_file(path),
                                    "tasks": [f for f in manifest["tasks"]]}


def cmd_build(args, out: str) -> int:
    from adaptcal_data import build, download, environment

    manifest = _load_manifest(out)
    manifest["environment"] = environment.record()
    manifest["notes"] = {
        "impulse_noise": "The corruption object's generator is set per call from the per-call seed, so every image "
                         "receives its own reproducible salt-and-pepper mask.",
        "severity_index": "Protocol severity k = 1..5 is passed to the corruption API as index k - 1.",
    }
    for task in _tasks(args.datasets):
        print(f"[{task.task_id}] input", flush=True)
        inp = download.ensure_input(task, args.cache)
        print(f"[{task.task_id}] build", flush=True)
        entry = build.build_task(task, os.path.join(args.cache, task.file_name), out,
                                 log=lambda m: print(m, flush=True))
        entry["input"] = inp
        manifest["tasks"][task.flag] = entry
        _write_combined_allocation(out, manifest)
        build.dump_json(manifest, _manifest_path(out))
        print(f"[{task.task_id}] done in {entry['build_seconds']} s", flush=True)
    return 0


def cmd_verify(args, out: str) -> int:
    from adaptcal_data import build, download, environment

    manifest = _load_manifest(out)
    diffs = environment.differences(manifest.get("environment", {}), environment.record())
    for d in diffs:
        print(f"environment difference: {d}")
    failures = 0
    flags = [t.flag for t in _tasks(args.datasets)] if args.datasets else list(manifest["tasks"])
    for flag in flags:
        task, entry = datasets.get(flag), manifest["tasks"][flag]
        inp = download.ensure_input(task, args.cache)
        if inp["sha256"] != entry["input"]["sha256"]:
            print(f"{flag}: input SHA-256 differs from manifest")
            failures += 1
            continue
        for art in entry["artifacts"].values():
            for kind in ("parquet", "rowmeta"):
                p = os.path.join(out, art[kind]["name"])
                if not os.path.exists(p) or build.sha256_file(p) != art[kind]["sha256"]:
                    print(f"{flag}: {art[kind]['name']} missing or altered")
                    failures += 1
        tmp = tempfile.mkdtemp(prefix=f"verify_{flag}_", dir=out)
        try:
            again = build.build_task(task, os.path.join(args.cache, task.file_name), tmp, log=lambda m: None)
            for name, art in entry["artifacts"].items():
                for kind in ("parquet", "rowmeta"):
                    if again["artifacts"][name][kind]["sha256"] != art[kind]["sha256"]:
                        print(f"{flag}: rebuilt {art[kind]['name']} differs")
                        failures += 1
            if again["allocation"]["sha256"] != entry["allocation"]["sha256"]:
                print(f"{flag}: rebuilt allocation table differs")
                failures += 1
        finally:
            shutil.rmtree(tmp)
        print(f"{flag}: {'ok' if not failures else 'FAILED'}", flush=True)
    return 1 if failures else 0


def cmd_audit(args, out: str) -> int:
    manifest = _load_manifest(out)
    for flag, e in manifest["tasks"].items():
        print(f"{flag}: duplicates {e['duplicates']}")
        for name, art in e["artifacts"].items():
            print(f"  {name}: near-duplicates {art['near_duplicates']}")
    return 0


def cmd_fidelity(args, out: str) -> int:
    from adaptcal_data import build, fidelity

    ok = True
    for name in args.datasets or ("retina", "breast"):
        task = fidelity.BREAST if name in ("breast", "breastmnist") else datasets.get(name)
        res = fidelity.check(task, args.cache, log=lambda m: print(m, flush=True))
        manifest = _load_manifest(out)  # re-read: builds may have updated it meanwhile
        manifest.setdefault("fidelity", {})[task.flag] = res
        ok &= res["passed"]
        print(f"{task.flag}: {'passed' if res['passed'] else 'FAILED'}", flush=True)
        build.dump_json(manifest, _manifest_path(out))
    return 0 if ok else 1


def cmd_info(args, out: str) -> int:
    for t in _tasks(args.datasets):
        print(f"{t.task_id:7s} {t.flag:12s} K={t.n_classes:2d} C={t.n_channels} {t.n_samples} {t.license} {t.url_224}")
    return 0


def cmd_download(args, out: str) -> int:
    from adaptcal_data import download

    for t in _tasks(args.datasets):
        print(t.task_id, download.ensure_input(t, args.cache))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the adaptcal_data CLI."""
    args = build_parser().parse_args(argv)
    args.cache = os.path.expanduser(args.cache)
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    return {"info": cmd_info, "download": cmd_download, "build": cmd_build, "verify": cmd_verify,
            "audit": cmd_audit, "fidelity": cmd_fidelity}[args.command](args, out)


if __name__ == "__main__":
    sys.exit(main())
