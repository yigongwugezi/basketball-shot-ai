"""Cache the two prespecified official validation videos and ball CSVs."""

import hashlib
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import cv2

from audit_racketvision import BASE, REVISION


HERE = Path(__file__).parent
INVENTORY = HERE / "racketvision_video_inventory_2026-09-21.json"
OUT = HERE / "racketvision_balltrack_official_val_qa_2026-09-21.json"
CACHE = Path(r"local/data/public_data/downloads/racketvision_balltrack_val")
KEYS = ("badminton/match144/000", "tennis/match170/000")
EXPANDED_KEYS = ("badminton/match153/000", "badminton/match154/000",
                 "tennis/match163/000", "tennis/match17/000")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expand", action="store_true")
    args = parser.parse_args()
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    assert inventory["revision"] == REVISION
    keys = EXPANDED_KEYS if args.expand else KEYS
    if args.expand:
        for sport in ("badminton", "tennis"):
            ranked = sorted((v["bytes"], k) for k, v in inventory["videos"].items()
                            if k.startswith(sport + "/") and v["official_split"] == "val")
            assert tuple(k for _, k in ranked[1:3]) == tuple(k for k in keys if k.startswith(sport + "/"))
    samples = []
    for key in keys:
        sport, match, rally = key.split("/")
        entry = inventory["videos"][key]
        assert entry["official_split"] == "val"
        video = CACHE / entry["path"]
        label = CACHE / sport / "labels" / f"{match}_{rally}_ball.csv"
        for path, remote in ((video, entry["path"]),
                             (label, f"{sport}/all/{match}/csv/{rally}_ball.csv")):
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with urlopen(BASE + remote, timeout=120) as response:
                    path.write_bytes(response.read())
        assert video.stat().st_size == entry["bytes"]
        cap = cv2.VideoCapture(str(video))
        assert cap.isOpened()
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        decoded = 0
        while cap.read()[0]:
            decoded += 1
        cap.release()
        samples.append({"sport": sport, "match": match, "rally": rally,
                        "official_split": "val", "cached_path": str(video),
                        "label_path": str(label), "bytes": entry["bytes"],
                        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                        "metadata_frames": entry["metadata_frames"],
                        "container_reported_frames": reported, "decoded_frames": decoded,
                        "width": width, "height": height, "fps": fps})
        print(key, decoded, "frames", flush=True)
    out = OUT.with_name("racketvision_balltrack_official_val_expansion_qa_2026-09-21.json") if args.expand else OUT
    out.write_text(json.dumps({"revision": REVISION, "samples": samples}, indent=2) + "\n",
                   encoding="utf-8")


if __name__ == "__main__":
    main()
