"""Cache three prespecified public table-tennis validation clips and sparse ball labels."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import cv2

from audit_racketvision import BASE, REVISION


HERE = Path(__file__).parent
INVENTORY = HERE / "racketvision_video_inventory_2026-09-21.json"
FREEZE = HERE / "racketvision_tabletennis_frame_index_pilot_freeze_2026-09-23.json"
OUT = HERE / "racketvision_tabletennis_frame_index_pilot_qa_2026-09-23.json"
CACHE = Path(r"local/data/public_data/downloads/racketvision_balltrack_val")


def main():
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    ranked = sorted((v["bytes"], key) for key, v in inventory["videos"].items()
                    if key.startswith("tabletennis/") and v["official_split"] == "val")
    assert inventory["revision"] == REVISION and [key for _, key in ranked[:3]] == freeze["keys"]
    samples = []
    for key in freeze["keys"]:
        sport, match, rally = key.split("/")
        entry = inventory["videos"][key]
        video = CACHE / entry["path"]
        label = CACHE / sport / "labels" / f"{match}_{rally}_ball.csv"
        for path, remote in ((video, entry["path"]),
                             (label, f"{sport}/all/{match}/csv/{rally}_ball.csv")):
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with urlopen(BASE + remote, timeout=120) as response:
                    path.write_bytes(response.read())
        assert video.stat().st_size == entry["bytes"]
        capture = cv2.VideoCapture(str(video))
        assert capture.isOpened()
        width, height = int(capture.get(3)), int(capture.get(4))
        fps = capture.get(5)
        frames = 0
        while capture.read()[0]:
            frames += 1
        capture.release()
        assert frames == entry["metadata_frames"]
        samples.append({"sport": sport, "match": match, "rally": rally,
                        "official_split": "val", "cached_path": str(video), "label_path": str(label),
                        "bytes": entry["bytes"], "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                        "metadata_frames": entry["metadata_frames"], "decoded_frames": frames,
                        "width": width, "height": height, "fps": fps})
        print(key, frames, flush=True)
    OUT.write_text(json.dumps({"revision": REVISION, "samples": samples}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
