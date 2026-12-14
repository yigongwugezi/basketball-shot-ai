"""Resume a large public file with independently verified HTTP range chunks."""

from __future__ import annotations

import argparse
import os
import re
import time
import urllib.request
from pathlib import Path


def remote_size(url: str, timeout: int) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return int(response.headers["Content-Length"])


def download(url: str, destination: Path, chunk_size: int, retries: int, timeout: int) -> None:
    total = remote_size(url, timeout)
    destination.parent.mkdir(parents=True, exist_ok=True)
    current = destination.stat().st_size if destination.exists() else 0
    if current > total:
        raise RuntimeError(f"partial file is larger than remote: {current} > {total}")

    started = time.monotonic()
    with destination.open("ab") as output:
        while current < total:
            end = min(current + chunk_size, total) - 1
            expected = end - current + 1
            for attempt in range(1, retries + 1):
                try:
                    request = urllib.request.Request(
                        url, headers={"Range": f"bytes={current}-{end}"}
                    )
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        content_range = response.headers.get("Content-Range", "")
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                        if response.status != 206 or not match:
                            raise RuntimeError(f"bad range response: {response.status} {content_range}")
                        if tuple(map(int, match.groups())) != (current, end, total):
                            raise RuntimeError(f"wrong range: {content_range}")
                        payload = response.read()
                    if len(payload) != expected:
                        raise RuntimeError(f"short chunk: {len(payload)} != {expected}")
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
                    current += len(payload)
                    elapsed = max(time.monotonic() - started, 0.001)
                    print(
                        f"{current}/{total} ({100 * current / total:.1f}%) "
                        f"{current / elapsed / 2**20:.1f} MiB/s",
                        flush=True,
                    )
                    break
                except Exception as error:
                    if attempt == retries:
                        raise
                    print(f"retry {attempt}/{retries}: {type(error).__name__}: {error}", flush=True)
                    time.sleep(min(2**attempt, 30))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--chunk-mib", type=int, default=128)
    parser.add_argument("--retries", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    download(args.url, args.destination, args.chunk_mib * 2**20, args.retries, args.timeout)


if __name__ == "__main__":
    main()
