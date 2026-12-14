"""Measure adjacent clip boundaries where official Anti-UAV410 splits share a name stem."""

import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parent
ARCHIVE = Path(r"local/data/public_data/Anti-UAV410.zip")
AUDIT = ROOT / "antiuav410_public_media_audit_2026-09-23.json"
OUT = ROOT / "antiuav410_split_boundary_audit_2026-09-23.json"


def main():
    rows = json.loads(AUDIT.read_text(encoding="utf-8"))["per_sequence"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["filename_group"]].append(row)
    result = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for group, clips in sorted(groups.items()):
            if len({clip["split"] for clip in clips}) < 2:
                continue
            clips.sort(key=lambda row: int(row["sequence"].split("_")[-1].split("-")[0]))
            for before, after in zip(clips, clips[1:]):
                if before["split"] == after["split"]:
                    continue
                paths = [f"{before['split']}/{before['sequence']}/{before['frames_jpg']:06d}.jpg",
                         f"{after['split']}/{after['sequence']}/000001.jpg"]
                images = [cv2.imdecode(np.frombuffer(archive.read(path), np.uint8), cv2.IMREAD_GRAYSCALE)
                          for path in paths]
                if images[0].shape != images[1].shape:
                    continue
                result.append({"group": group, "before_split": before["split"],
                               "after_split": after["split"], "boundary_jpgs": paths,
                               "mean_absolute_difference_8bit": float(np.abs(images[0].astype(float) -
                                                                           images[1].astype(float)).mean()),
                               "pearson_pixel_correlation": float(np.corrcoef(images[0].ravel(),
                                                                               images[1].ravel())[0, 1])})
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
