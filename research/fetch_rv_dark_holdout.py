"""Fetch five preregistered, match-separated public train clips for frozen decoder check."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "85157ca21faa2abca96d837dd2b963738029bcc8"
BASE = f"https://huggingface.co/datasets/linfeng302/RacketVision/resolve/{REVISION}/"
ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
NAMES = ("match17_002", "match18_001", "match19_001", "match20_001", "match21_002")


def fetch(remote, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        temp = dest.with_suffix(dest.suffix + ".partial")
        with urlopen(BASE + remote, timeout=120) as source, temp.open("wb") as out:
            while chunk := source.read(1 << 20):
                out.write(chunk)
        temp.replace(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {"url": BASE + remote, "path": str(dest), "bytes": dest.stat().st_size, "sha256": digest}


def main():
    files = []
    for name in NAMES:
        match, rally = name.split("_")
        video = f"tabletennis/videos/{name}.mp4"
        label = f"tabletennis/all/{match}/csv/{rally}_ball.csv"
        files += [fetch(video, ROOT / "videos" / f"{name}.mp4"),
                  fetch(label, ROOT / "labels" / f"{name}_ball.csv")]
        print(name, "downloaded and hashed", flush=True)
    output = ROOT / "balltrack_dark_holdout_manifest.json"
    output.write_text(json.dumps({"revision": REVISION, "names": NAMES, "files": files}, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
