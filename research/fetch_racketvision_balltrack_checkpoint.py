"""Fetch the pinned official BallTrack checkpoint and verify its LFS SHA-256."""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen


REVISION = "a3760773233a0988c9605259743fbdd87c59d3a3"
SHA256 = "00d707b9db7a49561c411e4765956e79bcd7c7e20c7a0a535073440b3e972342"
SIZE = 46585585
DEST = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack/checkpoints/balltrack_best.pth")
URL = ("https://huggingface.co/linfeng302/RacketVision-Models/resolve/"
       + REVISION + "/checkpoints/balltrack_best.pth")


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        with urlopen(URL, timeout=120) as response, DEST.open("wb") as target:
            shutil.copyfileobj(response, target)
    data = DEST.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != SIZE or digest != SHA256:
        raise ValueError(f"Checkpoint mismatch: size={len(data)} sha256={digest}")
    print(f"Verified {DEST}: {len(data)} bytes, SHA-256 {digest}")


if __name__ == "__main__":
    main()
