"""Decode two pinned RacketVision development videos and overlay ball labels."""

import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from audit_racketvision import BASE, REVISION, get


ROOT = Path(__file__).parent
INVENTORY = ROOT / "racketvision_video_inventory_2026-09-21.json"
SPLIT = ROOT / "racketvision_table_fresh_gap_split_v2.json"
OUTPUT = ROOT / "racketvision_video_sample_qa_2026-09-21.json"
CACHE = Path(r"local/data/public_data/downloads/racketvision_video_qa")
IMAGE_DIR = ROOT / "racketvision_video_qa"


def visible_rows(match, rally):
    text = get(f"tabletennis/all/{match}/csv/{rally}_ball.csv")
    return [(int(row["Frame"]), float(row["X"]), float(row["Y"]))
            for row in csv.DictReader(io.StringIO(text)) if row["Visibility"] == "1"]


def choose(split_name, split, inventory):
    ranked = sorted(split["splits"][split_name]["clips"],
                    key=lambda pair: (inventory["videos"][f"tabletennis/{pair[0]}/{pair[1]}"]["bytes"], pair))
    for match, rally in ranked:
        rows = visible_rows(match, rally)
        if rows:
            return match, rally, rows
    raise ValueError(f"No visible-ball clip in {split_name}")


def audit_one(split_name, match, rally, rows, inventory):
    entry = inventory["videos"][f"tabletennis/{match}/{rally}"]
    path = CACHE / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(BASE + entry["path"], timeout=120) as response:
            path.write_bytes(response.read())
    data = path.read_bytes()
    if len(data) != entry["bytes"]:
        raise ValueError(f"Downloaded size mismatch: {path}")
    digest = hashlib.sha256(data).hexdigest()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    indices = sorted({0, len(rows) // 4, len(rows) // 2, 3 * len(rows) // 4, len(rows) - 1})
    targets = {rows[index][0]: rows[index] for index in indices}
    frames = {}
    decoded = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if decoded in targets:
            frames[decoded] = frame
        decoded += 1
    capture.release()
    if set(frames) != set(targets):
        raise ValueError(f"Could not decode all chosen label frames: {set(targets)-set(frames)}")
    IMAGE_DIR.mkdir(exist_ok=True)
    tiles = []
    crops = []
    for number, (_, x, y) in sorted(targets.items()):
        frame = frames[number].copy()
        px, py = round(x), round(y)
        pad = 100
        crop = frame[max(0, py - pad):min(height, py + pad),
                     max(0, px - pad):min(width, px + pad)].copy()
        center = (px - max(0, px - pad), py - max(0, py - pad))
        cv2.circle(crop, center, 16, (0, 0, 255), 2)
        crops.append(cv2.resize(crop, (320, 320)))
        cv2.circle(frame, (round(x), round(y)), 12, (0, 0, 255), 3)
        cv2.putText(frame, f"{split_name} {match}/{rally} frame {number} ({x:.1f},{y:.1f})",
                    (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(frame, (640, 360)))
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
        crops.append(np.zeros_like(crops[0]))
    sheet_path = IMAGE_DIR / f"tabletennis_{split_name}_{match}_{rally}.png"
    cv2.imwrite(str(sheet_path), np.vstack([np.hstack(tiles[i:i + 2]) for i in (0, 2, 4)]))
    crop_path = IMAGE_DIR / f"tabletennis_{split_name}_{match}_{rally}_crops.png"
    cv2.imwrite(str(crop_path), np.vstack([np.hstack(crops[i:i + 2]) for i in (0, 2, 4)]))
    return {"split": split_name, "match": match, "rally": rally,
            "path": entry["path"], "cached_path": str(path), "bytes": len(data),
            "sha256": digest, "metadata_frames": entry["metadata_frames"],
            "container_reported_frames": reported_frames, "decoded_frames": decoded,
            "width": width, "height": height, "fps": fps,
            "visible_label_rows": len(rows), "sampled_label_frames": sorted(targets),
            "label_frames_outside_decoded_video": sum(frame >= decoded for frame, _, _ in rows),
            "contact_sheet": str(sheet_path), "crop_sheet": str(crop_path)}


def main():
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    assert inventory["revision"] == split["revision"] == REVISION
    results = []
    for name in ("train", "val"):
        match, rally, rows = choose(name, split, inventory)
        results.append(audit_one(name, match, rally, rows, inventory))
    OUTPUT.write_text(json.dumps({"revision": REVISION, "samples": results}, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
