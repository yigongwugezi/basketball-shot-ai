"""Resume the eleven official CST Anti-UAV split archive parts from public Drive."""

import hashlib
import json
import sys
import time
from pathlib import Path

import requests


ROOT = Path(r"local/data/public_data/CST-AntiUAV")
FILES = {
    "z01": "12il79A75af_ahfQEakKtzrA3LEqWTn2G",
    "z02": "1bWscp-86dgeZ8mLUNQkoLCzLZGA7wvkt",
    "z03": "1V6jql4Kiq6ReTv61sEh3Rx8Yxi2ZYcJw",
    "z04": "1pq7XRB34DI3oMANx1HqU8M3Ah11VJESa",
    "z05": "1XRkXugzW7Aije4vy6dEZHs1fIy6-b5i9",
    "z06": "1PJgfgMbQpQ5kmYaGw51qwdOAUxc03Wt9",
    "z07": "1HMfUlGTOhinMPKRwmt9gYfPZq8OV28dl",
    "z08": "1YlL527rZ6SYgIj-8IN-Mb1vhqJe_kvG5",
    "z09": "1QvqlSLm_XuPBnpYDcFDBJxY7UG0MKoZ_",
    "z10": "1zCALY_qU2KI8NZF_pQ-kSNVP0nCNpR4l",
    "zip": "14zO4bcudHkY2DxmbLyiRKlHpUg6vIv0d",
}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for ext in (sys.argv[1:] or FILES):
        file_id = FILES[ext]
        path = ROOT / f"CST-AntiUAV.{ext}"
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        head = requests.head(url, timeout=(15, 30), allow_redirects=True)
        head.raise_for_status()
        total = int(head.headers["Content-Length"])
        if total <= 0 or not head.headers.get("Content-Type", "").startswith("application/octet-stream"):
            raise RuntimeError(f"Official Drive part {ext} is not serving binary data (quota/confirmation page)")
        assert not path.exists() or path.stat().st_size <= total
        for attempt in range(12):
            have = path.stat().st_size if path.exists() else 0
            if have == total:
                break
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    if have:
                        assert response.status_code == 206
                        content_range = response.headers["Content-Range"]
                        assert content_range.startswith(f"bytes {have}-")
                        assert int(content_range.rsplit("/", 1)[1]) == total
                    else:
                        assert response.status_code == 200
                        assert int(response.headers["Content-Length"]) == total
                    assert response.headers.get("Content-Type", "").startswith(
                        "application/octet-stream"
                    )
                    print("START", ext, "have", have, "total", total, "try", attempt + 1, flush=True)
                    with path.open("ab") as dst:
                        last_report = have
                        for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                            if block:
                                dst.write(block)
                                if dst.tell() - last_report >= 512 * 1024 * 1024:
                                    print("PROGRESS", ext, dst.tell(), flush=True)
                                    last_report = dst.tell()
                assert path.stat().st_size == total
                break
            except (requests.RequestException, OSError) as exc:
                print("RETRY", ext, type(exc).__name__, str(exc)[:120], flush=True)
                time.sleep(2)
        else:
            raise RuntimeError(f"Cannot complete {ext}; bytes present: {path.stat().st_size}")
        manifest[ext] = {"bytes": total, "sha256": checksum(path), "drive_id": file_id}
        print("DONE", ext, manifest[ext]["bytes"], manifest[ext]["sha256"], flush=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
