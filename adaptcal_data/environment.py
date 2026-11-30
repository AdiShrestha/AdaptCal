"""Record of the conversion environment (library versions and the ImageMagick installation)."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
import shutil
import subprocess
import sys

PACKAGES = ("numpy", "pyarrow", "pillow", "torch", "torchvision", "wand", "opencv-python-headless", "scipy",
            "scikit-image", "medmnistc")


def _run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def imagemagick() -> dict:
    """ImageMagick version, the library file the binding loads (with its SHA-256) and its package dependencies."""
    import wand.api  # deferred: the corruption module sets thread limits before this import

    lib = getattr(wand.api.library, "_name", None)
    sha = None
    if lib:
        with open(lib, "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
    deps = {}
    names = (_run(["brew", "deps", "--installed", "imagemagick"]) or "").split()
    for name in names:
        line = _run(["brew", "list", "--versions", name])
        deps[name] = line.split(" ", 1)[1] if line and " " in line else line
    return {
        "version": (_run(["magick", "-version"]) or "").splitlines()[:1],
        "package": _run(["brew", "list", "--versions", "imagemagick"]),
        "library": lib,
        "library_sha256": sha,
        "dependencies": deps,
    }


def record() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "imagemagick": imagemagick(),
    }


def differences(recorded: dict, current: dict) -> list[str]:
    """Human-readable differences between two environment records (ignoring the platform string)."""
    out = []
    if recorded.get("python") != current.get("python"):
        out.append(f"python {recorded.get('python')} -> {current.get('python')}")
    for p, v in recorded.get("packages", {}).items():
        if current.get("packages", {}).get(p) != v:
            out.append(f"{p} {v} -> {current.get('packages', {}).get(p)}")
    ri, ci = recorded.get("imagemagick", {}), current.get("imagemagick", {})
    for key in ("version", "library_sha256", "dependencies"):
        if ri.get(key) != ci.get(key):
            out.append(f"imagemagick {key} differs")
    return out
