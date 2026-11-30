"""Download the pinned DINOv2 ViT-S/14 weights and verify SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REPO_ID = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
FILENAME = "model.safetensors"
EXPECTED_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
EXPECTED_BYTES = 88_249_960
WEIGHTS_URL = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{FILENAME}"
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "source" / "weights" / "dinov2_vits14.safetensors"


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_weights(dest: Path = DEFAULT_DEST) -> Path:
    """Ensure ``dest`` contains the pinned DINOv2 ViT-S/14 safetensors checkpoint."""
    dest = dest.expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        size = dest.stat().st_size
        digest = sha256_file(dest)
        if size == EXPECTED_BYTES and digest == EXPECTED_SHA256:
            return dest
        raise RuntimeError(
            f"Existing weights at {dest} failed checksum: got {size} bytes / {digest}, "
            f"expected {EXPECTED_BYTES} bytes / {EXPECTED_SHA256}"
        )

    tmp = dest.with_suffix(".safetensors.part")
    req = urllib.request.Request(WEIGHTS_URL, headers={"User-Agent": "adaptcal/0.1"})
    digest = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
        got = digest.hexdigest()
        if total != EXPECTED_BYTES or got != EXPECTED_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded weights failed verification: got {total} bytes / {got}, "
                f"expected {EXPECTED_BYTES} bytes / {EXPECTED_SHA256}"
            )
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch pinned DINOv2 ViT-S/14 safetensors weights.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination file path.")
    args = parser.parse_args(argv)
    path = fetch_weights(args.dest)
    print(f"verified {path.name} ({EXPECTED_BYTES} bytes, sha256={EXPECTED_SHA256})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
