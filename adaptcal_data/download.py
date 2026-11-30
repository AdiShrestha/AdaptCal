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
    """Download ``task``'s 224 px file into ``cache`` if missing, then verify its MD5. Returns its digests."""
    os.makedirs(cache, exist_ok=True)
    final = os.path.join(cache, task.file_name)
    if not os.path.exists(final):
        part = final + ".part"
        size = remote_size(task.url_224)
        have = os.path.getsize(part) if os.path.exists(part) else 0
        free = shutil.disk_usage(cache).free
        if free - (size - have) < floor:
            raise OSError(f"downloading {task.file_name} ({size - have} bytes) would leave less than "
                          f"{floor / 1024**3:.0f} GiB free ({free / 1024**3:.1f} GiB free now)")
        if have < size:
            headers = {"User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(task.url_224, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "ab" if have else "wb") as out:
                if have and resp.status != 206:
                    raise OSError("server ignored the range request; delete the partial file and retry")
                shutil.copyfileobj(resp, out, length=16 * 1024 * 1024)
        if os.path.getsize(part) != size:
            raise OSError(f"{task.file_name}: incomplete download")
        os.replace(part, final)
    d = digests(final)
    if d["md5"] != task.md5_224:
        raise ChecksumError(f"{task.file_name}: MD5 {d['md5']} != publisher {task.md5_224}")
    return {"url": task.url_224, "publisher_md5": task.md5_224, **d}
