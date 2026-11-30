"""Command-line entry point for the AdaptCal data package."""

from __future__ import annotations

import argparse
import sys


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
        ("verify", "Re-hash inputs/outputs and verify manifest integrity."),
        ("audit", "Report duplicate and near-duplicate statistics."),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--cache", default="~/adaptcal-data/cache", help="Input download cache directory.")
        sp.add_argument("--out", default="~/adaptcal-data/out", help="Output artefact directory.")
        sp.add_argument("--datasets", nargs="*", default=None, help="Subset of task ids to process.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the adaptcal_data CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    raise NotImplementedError(f"Command {args.command!r} is not implemented yet.")


if __name__ == "__main__":
    sys.exit(main())
