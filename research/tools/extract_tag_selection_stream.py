"""Stream selected TAG files from a large tar.gz using retryable HTTP ranges."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path


class RangeReader(io.RawIOBase):
    def __init__(self, url: str, chunk_size: int, retries: int, timeout: int):
        self.url = url
        self.chunk_size = chunk_size
        self.retries = retries
        self.timeout = timeout
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            self.total = int(response.headers["Content-Length"])
        self.position = 0
        self.buffer = b""
        self.buffer_position = 0
        self.started = time.monotonic()

    def readable(self) -> bool:
        return True

    def _fetch(self) -> None:
        start = self.position
        end = min(start + self.chunk_size, self.total) - 1
        expected = end - start + 1
        for attempt in range(1, self.retries + 1):
            try:
                request = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if response.status != 206 or not match:
                        raise RuntimeError(f"bad range response: {response.status} {content_range}")
                    if tuple(map(int, match.groups())) != (start, end, self.total):
                        raise RuntimeError(f"wrong range: {content_range}")
                    payload = response.read()
                if len(payload) != expected:
                    raise RuntimeError(f"short chunk: {len(payload)} != {expected}")
                self.buffer = payload
                self.buffer_position = 0
                elapsed = max(time.monotonic() - self.started, 0.001)
                print(
                    f"compressed {end + 1}/{self.total} ({100 * (end + 1) / self.total:.1f}%) "
                    f"{(end + 1) / elapsed / 2**20:.1f} MiB/s",
                    flush=True,
                )
                return
            except Exception as error:
                if attempt == self.retries:
                    raise
                print(f"retry {attempt}/{self.retries}: {type(error).__name__}: {error}", flush=True)
                time.sleep(min(2**attempt, 30))

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.total:
            return b""
        if size is None or size < 0:
            size = self.total - self.position
        result = bytearray()
        while len(result) < size and self.position < self.total:
            if self.buffer_position >= len(self.buffer):
                self._fetch()
            take = min(size - len(result), len(self.buffer) - self.buffer_position)
            result += self.buffer[self.buffer_position : self.buffer_position + take]
            self.buffer_position += take
            self.position += take
        return bytes(result)


def selected_ids(path: Path) -> set[str]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    return {
        item["video_id"]
        for split in protocol["selected"].values()
        for item in split
    }


def target_path(member_name: str, ids: set[str], destination: Path) -> Path | None:
    parts = Path(member_name).parts
    for kind in ("JPEGImages", "Annotations", "Points"):
        if kind not in parts:
            continue
        index = parts.index(kind)
        suffix = parts[index + 1 :]
        if kind == "Points":
            if len(suffix) == 1 and Path(suffix[0]).stem in ids:
                return destination / kind / suffix[0]
        elif len(suffix) == 2 and suffix[0] in ids:
            return destination / kind / suffix[0] / suffix[1]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("selection", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--chunk-mib", type=int, default=32)
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    protocol = json.loads(args.selection.read_text(encoding="utf-8"))
    ids = selected_ids(args.selection)
    expected_frames = sum(
        item["frames"] for split in protocol["selected"].values() for item in split
    )
    expected = {"JPEGImages": expected_frames, "Annotations": expected_frames, "Points": len(ids)}
    reader = RangeReader(args.url, args.chunk_mib * 2**20, args.retries, args.timeout)
    counts = {"JPEGImages": 0, "Annotations": 0, "Points": 0}
    with tarfile.open(fileobj=reader, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            target = target_path(member.name, ids, args.destination)
            if target is None:
                continue
            kind = target.relative_to(args.destination).parts[0]
            if target.exists() and target.stat().st_size == member.size:
                counts[kind] += 1
                continue
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"cannot read {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".partial")
            with temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=2**20)
                output.flush()
                os.fsync(output.fileno())
            if temporary.stat().st_size != member.size:
                raise RuntimeError(f"short extracted file: {member.name}")
            temporary.replace(target)
            counts[kind] += 1
            if sum(counts.values()) % 500 == 0:
                print(f"selected {counts}", flush=True)
            if counts == expected:
                break
    if counts != expected:
        raise RuntimeError(f"incomplete selection: {counts} != {expected}")
    print(f"complete {counts}", flush=True)


if __name__ == "__main__":
    main()
