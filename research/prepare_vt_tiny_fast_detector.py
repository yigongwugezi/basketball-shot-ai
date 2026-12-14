"""Prepare a small public-data RGB/IR YOLO detector trial; split by DJI stem."""

import collections
import hashlib
import json
import zipfile
from pathlib import Path

ARCHIVE = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
OUT = Path(r"local/data/public_data/vt_tiny_fast_detector_v1")
CLASSES = ["ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane"]

with zipfile.ZipFile(ARCHIVE) as archive:
    docs = {mod: json.loads(archive.read(
        f"VT-Tiny-MOT/annotations/instances_{mod}_train2017.json"))
            for mod in ("00", "01")}
    for mod, doc in docs.items():
        boxes = collections.defaultdict(list)
        for annotation in doc["annotations"]:
            boxes[annotation["image_id"]].append(annotation)
        for image in doc["images"]:
            video = image["file_name"].split("/")[0]
            stem = video.rsplit("_", 1)[0]
            frame = image["mot_frame_id"]
            if frame % 16:
                continue
            fold = "val" if int(hashlib.sha256(stem.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
            name = f"{video}_{mod}_{frame:05d}"
            jpg = OUT / "images" / fold / f"{name}.jpg"
            txt = OUT / "labels" / fold / f"{name}.txt"
            jpg.parent.mkdir(parents=True, exist_ok=True)
            txt.parent.mkdir(parents=True, exist_ok=True)
            jpg.write_bytes(archive.read(f"VT-Tiny-MOT/train2017/{image['file_name']}"))
            labels = []
            for item in boxes[image["id"]]:
                x, y, w, h = item["bbox"]
                if w <= 0 or h <= 0:
                    continue
                labels.append(f"{item['category_id']} {(x+w/2)/image['width']:.7f} "
                              f"{(y+h/2)/image['height']:.7f} {w/image['width']:.7f} "
                              f"{h/image['height']:.7f}")
            txt.write_text("\n".join(labels) + "\n", encoding="ascii")

(OUT / "dataset.yaml").write_text(
    f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n"
    + "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
    encoding="utf-8")
print({fold: len(list((OUT / 'images' / fold).glob('*.jpg'))) for fold in ('train', 'val')})
