"""Resumable download of the official 224 px inputs with checksum verification."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request

from adaptcal_data.datasets import Task

FREE_FLOOR = 20 * 1024**3
USER_AGENT = "adaptcal-data/0.1"


class ChecksumError(RuntimeError):
    """The downloaded file does not match the publisher's MD5."""


def digests(path: str) -> dict:
    """MD5, SHA-256 and byte size of a file."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    n = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(16 * 1024 * 1024):
            md5.update(chunk)
            sha.update(chunk)
            n += len(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest(), "bytes": n}


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Length"])


def ensure_input(task: Task, cache: str, floor: int = FREE_FLOOR) -> dict:
    """Download and verify an official image archive."""
    return ensure_file(task.file_name, task.url_224, task.md5_224, cache, floor=floor)


def ensure_file(name: str, url: str, md5: str, cache, *, floor: int = FREE_FLOOR,
                sha256: str | None = None, size_bytes: int | None = None) -> dict:
    """Fetch one release file, enforce its supplied pins and return the observed digests."""
    os.makedirs(cache, exist_ok=True)
    final = os.path.join(cache, name)
    if not os.path.exists(final):
        part = final + ".part"
        size = size_bytes if size_bytes is not None else remote_size(url)
        have = os.path.getsize(part) if os.path.exists(part) else 0
        free = shutil.disk_usage(cache).free
        if free - (size - have) < floor:
            raise OSError(f"downloading {name} ({size - have} bytes) would leave less than "
                          f"{floor / 1024**3:.0f} GiB free ({free / 1024**3:.1f} GiB free now)")
        if have < size:
            headers = {"User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "ab" if have else "wb") as out:
                if have and (resp.status != 206 or resp.headers.get("Content-Range") != f"bytes {have}-{size - 1}/{size}"):
                    raise OSError(f"{name}: server did not return the requested byte range")
                shutil.copyfileobj(resp, out, length=16 * 1024 * 1024)
        if os.path.getsize(part) != size:
            raise OSError(f"{name}: incomplete download")
        os.replace(part, final)
    d = digests(final)
    if d["md5"] != md5:
        raise ChecksumError(f"{name}: MD5 {d['md5']} != publisher {md5}")
    if sha256 is not None and d["sha256"] != sha256:
        raise ChecksumError(f"{name}: SHA-256 {d['sha256']} != pinned {sha256}")
    if size_bytes is not None and d["bytes"] != size_bytes:
        raise ChecksumError(f"{name}: {d['bytes']} bytes != pinned {size_bytes}")
    return {"url": url, "publisher_md5": md5, **d}
