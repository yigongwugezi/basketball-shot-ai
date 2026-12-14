"""Build source-isolated DeepSport development YOLO images from public 3D ball GT."""

import hashlib
import json
import statistics
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/deepsport-v8.zip")
ARCHIVE_SHA = "306ed1df96eb81e92d61c6620dee47ba1e818d2d68d2b1c152fd2754f4462a9c"
OUTPUT = Path(r"local/data/experiments/DEEPSPORT_ARENA_SUPERVISED_V1/dataset")
TEST_ARENAS = {"KS-FR-CAEN", "KS-FR-LIMOGES", "KS-FR-ROANNE"}
VAL_ARENAS = {"KS-FR-BOURGEB", "KS-FR-NANCY", "KS-FR-VICHY"}
BALL_DIAMETER_COORD_UNITS = 23.0


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project(points, calibration):
    xy, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 3),
        np.asarray(calibration["R"], dtype=np.float64).reshape(3, 3),
        np.asarray(calibration["T"], dtype=np.float64),
        np.asarray(calibration["KK"], dtype=np.float64).reshape(3, 3),
        np.asarray(calibration["kc"], dtype=np.float64))
    return xy.reshape(-1, 2)


def main():
    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("archive hash changed")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"output already exists: {OUTPUT}")
    for split in ("train", "val"):
        (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
        for record in records:
            arena = record["arena_label"]
            if arena in TEST_ARENAS:
                continue  # Do not open a test image or calibration in data preparation.
            split = "val" if arena in VAL_ARENAS else "train"
            ball = next(a for a in record["annotations"] if a["type"] == "ball")
            camera = ball["image"] + 1
            stem = f"{arena}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
            calibration = json.loads(archive.read(stem + ".json"))["calibration"]
            image_bytes = archive.read(stem + "_0.png")
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            if (height, width) != (calibration["img_height"], calibration["img_width"]):
                raise ValueError(f"image/calibration mismatch: {stem}")
            center = np.asarray(ball["center"], dtype=float)
            points = [center, center + [0, 0, BALL_DIAMETER_COORD_UNITS / 2],
                      center - [0, 0, BALL_DIAMETER_COORD_UNITS / 2]]
            xy = project(points, calibration)
            cx, cy = map(float, xy[0])
            diameter = float(np.linalg.norm(xy[1] - xy[2]))
            if not (0 <= cx < width and 0 <= cy < height and 8 <= diameter <= 60):
                raise ValueError(f"invalid projected target: {stem}: {cx}, {cy}, {diameter}")
            filename = f"{arena}_{record['game_id']}_cam{camera}_{record['timestamp']}"
            image_path = OUTPUT / "images" / split / (filename + ".png")
            label_path = OUTPUT / "labels" / split / (filename + ".txt")
            image_path.write_bytes(image_bytes)
            if ball["visible"]:
                x1, y1 = max(0.0, cx - diameter / 2), max(0.0, cy - diameter / 2)
                x2, y2 = min(float(width), cx + diameter / 2), min(float(height), cy + diameter / 2)
                label = f"0 {(x1+x2)/(2*width):.9f} {(y1+y2)/(2*height):.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}\n"
            else:
                label = ""
            label_path.write_text(label, encoding="ascii")
            rows.append({"key": stem, "arena": arena, "game": record["game_id"],
                         "split": split, "visible": ball["visible"],
                         "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                         "image_size": [width, height], "center_xy": [cx, cy],
                         "apparent_diameter_px": diameter,
                         "label": label.strip()})
    if len(rows) != 123 or sum(r["visible"] for r in rows) != 105:
        raise ValueError("development denominator changed")
    counts = {split: {"images": sum(r["split"] == split for r in rows),
                      "visible": sum(r["split"] == split and r["visible"] for r in rows),
                      "invisible": sum(r["split"] == split and not r["visible"] for r in rows),
                      "arenas": dict(Counter(r["arena"] for r in rows if r["split"] == split))}
              for split in ("train", "val")}
    manifest = {"archive": str(ARCHIVE), "archive_sha256": ARCHIVE_SHA,
                "output": str(OUTPUT), "ball_diameter_coordinate_units": BALL_DIAMETER_COORD_UNITS,
                "bbox": "square centered on public 3D ball center; side equals projected vertical 23-unit physical diameter, clipped to image",
                "test_arenas_never_opened": sorted(TEST_ARENAS),
                "validation_arenas": sorted(VAL_ARENAS),
                "counts": counts,
                "development_visible_diameter_px": {"min": min(r["apparent_diameter_px"] for r in rows if r["visible"]),
                                                    "median": statistics.median(r["apparent_diameter_px"] for r in rows if r["visible"]),
                                                    "max": max(r["apparent_diameter_px"] for r in rows if r["visible"])},
                "rows": rows}
    (OUTPUT / "data.yaml").write_text(f"path: {OUTPUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n", encoding="utf-8")
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "counts": counts,
                      "visible_diameter_px": manifest["development_visible_diameter_px"]}, indent=2))


if __name__ == "__main__":
    main()
