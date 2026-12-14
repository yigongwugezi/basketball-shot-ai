"""Diagnose, but do not assume, continuity between split clips with one DJI stem."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
AUDIT = Path(__file__).with_name("vt_tiny_mot_coco_media_audit_2026-09-23.json")
OUT = Path(__file__).with_name("vt_tiny_mot_split_continuity_audit_2026-09-23.json")


def audit():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    names = {name: split for split in ("train", "test")
             for name in data["splits"][split]["00"]["video_names"]}
    grouped = {}
    for name in names:
        stem, number = name.rsplit("_", 1)
        grouped.setdefault(stem, []).append((int(number), name))
    with zipfile.ZipFile(ROOT) as archive:
        members = set(archive.namelist())
        def paths(video, modality):
            prefix = f"VT-Tiny-MOT/{names[video]}2017/{video}/{modality}/"
            return sorted(n for n in members if n.startswith(prefix) and n.endswith(".jpg"))
        def gray(path):
            return np.asarray(Image.open(io.BytesIO(archive.read(path))).convert("L"), dtype=np.int16)
        def mae(a, b):
            return round(float(np.abs(gray(a)-gray(b)).mean()), 4)
        comparisons = []
        for stem, clips in sorted(grouped.items()):
            clips.sort()
            for (number, before), (next_number, after) in zip(clips, clips[1:]):
                if names[before] == names[after] or next_number != number + 1:
                    continue
                row = {"stem": stem, "before": before, "after": after,
                       "before_split": names[before], "after_split": names[after]}
                for modality in ("00", "01"):
                    left, right = paths(before, modality), paths(after, modality)
                    row[modality] = {"last_to_first_mae": mae(left[-1], right[0]),
                                     "within_before_mae": mae(left[-2], left[-1]),
                                     "within_after_mae": mae(right[0], right[1])}
                comparisons.append(row)
    OUT.write_text(json.dumps(comparisons, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    audit()
