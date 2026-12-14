"""Fetch the two official YOLO11 checkpoints used by the CPU baseline."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
MODELS = {
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11n-pose.pt": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
}


def fetch(name, expected):
    target = ROOT / name
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Unexpected checksum for {name}. Move your copy aside and retry.")
        return
    with urlopen(BASE + name, timeout=90) as response:
        data = response.read(8 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"Checksum failed for {name}. Check the official release and your network.")
    with NamedTemporaryFile(dir=ROOT, delete=False) as handle:
        handle.write(data)
    Path(handle.name).replace(target)


if __name__ == "__main__":
    for filename, digest in MODELS.items():
        fetch(filename, digest)
        print(f"{filename} verified")

