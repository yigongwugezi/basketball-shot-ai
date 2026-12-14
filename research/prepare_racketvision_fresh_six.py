"""Cache six frozen author-published RacketVision validation clips and labels."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import cv2

from audit_racketvision import BASE, REVISION


HERE = Path(__file__).parent
CACHE = Path(r"local/data/public_data/downloads/racketvision_balltrack_val")


def main():
    inventory = json.loads((HERE / "racketvision_video_inventory_2026-09-21.json").read_text())
    freeze = json.loads((HERE / "racketvision_fresh_six_selection_freeze_2026-09-24.json").read_text())
    assert inventory["revision"] == freeze["dataset_revision"] == REVISION
    used = {"badminton": {"match144", "match153", "match154"},
            "tennis": {"match170", "match163", "match17"},
            "tabletennis": {"match34", "match6", "match39"}}
    selected = []
    for sport in used:
        ranked = sorted((v["bytes"], key) for key, v in inventory["videos"].items()
                        if key.startswith(sport + "/") and v["official_split"] == "val"
                        and key.split("/")[1] not in used[sport])
        selected.extend(key for _, key in ranked[:2])
    assert selected == freeze["keys"]
    samples = []
    for key in selected:
        sport, match, rally = key.split("/")
        entry = inventory["videos"][key]
        video = CACHE / entry["path"]
        label = CACHE / sport / "labels" / f"{match}_{rally}_ball.csv"
        for local, remote in ((video, entry["path"]),
                              (label, f"{sport}/all/{match}/csv/{rally}_ball.csv")):
            local.parent.mkdir(parents=True, exist_ok=True)
            if not local.exists():
                with urlopen(BASE + remote, timeout=120) as response:
                    local.write_bytes(response.read())
        assert video.stat().st_size == entry["bytes"]
        capture = cv2.VideoCapture(str(video))
        assert capture.isOpened()
        width, height, fps = int(capture.get(3)), int(capture.get(4)), capture.get(5)
        frames = 0
        while capture.read()[0]:
            frames += 1
        capture.release()
        assert frames == entry["metadata_frames"]
        samples.append({"sport": sport, "match": match, "rally": rally, "official_split": "val",
                        "cached_path": str(video), "label_path": str(label), "bytes": entry["bytes"],
                        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                        "decoded_frames": frames, "width": width, "height": height, "fps": fps})
        print(key, frames, flush=True)
    out = HERE / "racketvision_fresh_six_qa_2026-09-24.json"
    out.write_text(json.dumps({"revision": REVISION, "samples": samples}, indent=2) + "\n")


if __name__ == "__main__":
    main()
