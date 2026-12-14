"""Schema and denominator audit of the public PadelTracker100 v2 label ZIP."""

import csv
import io
import json
import re
import zipfile
from collections import Counter


ZIP = r"local/data/public_data/downloads/padeltracker100_v2_labels.zip"


def frame_number(name):
    match = re.search(r"frame_(\d+)", name, re.I)
    return int(match.group(1)) if match else None


def audit():
    results = {}
    with zipfile.ZipFile(ZIP) as archive:
        for name in ("2022_BCN_FinalF_1", "2022_BCN_FinalM_1"):
            datasets = {
                kind: json.loads(archive.read(f"{name}_{kind}.json"))
                for kind in ("ball", "pose")
            }
            shots = list(csv.DictReader(io.StringIO(archive.read(f"{name}_shots.csv").decode("utf-8-sig")), delimiter=";"))
            image_maps = {
                kind: {image["id"]: frame_number(image["file_name"]) for image in data["images"]}
                for kind, data in datasets.items()
            }
            shot_frames = {frame_number(row["file_name"]) for row in shots}
            positive = [row for row in shots if row["has_shot"] == "1"]
            runs = 0
            prior = None
            for frame in sorted(frame_number(row["file_name"]) for row in positive):
                if prior is None or frame != prior + 1:
                    runs += 1
                prior = frame
            results[name] = {
                "ball_images": len(datasets["ball"]["images"]),
                "ball_boxes": len(datasets["ball"]["annotations"]),
                "ball_annotated_frames": len({image_maps["ball"][a["image_id"]] for a in datasets["ball"]["annotations"]}),
                "ball_categories": [c["name"] for c in datasets["ball"]["categories"]],
                "ball_annotation_keys": sorted(datasets["ball"]["annotations"][0]),
                "pose_images": len(datasets["pose"]["images"]),
                "pose_people": len(datasets["pose"]["annotations"]),
                "pose_annotation_keys": sorted(datasets["pose"]["annotations"][0]),
                "shot_rows": len(shots),
                "shot_positive_frames": len(positive),
                "shot_positive_runs": runs,
                "shot_categories": dict(Counter(row["category"] for row in positive)),
                "shot_frames_without_ball_image": len(shot_frames - set(image_maps["ball"].values())),
                "shot_frames_without_pose_image": len(shot_frames - set(image_maps["pose"].values())),
                "shot_positive_without_ball_box": len({frame_number(row["file_name"]) for row in positive} - {image_maps["ball"][a["image_id"]] for a in datasets["ball"]["annotations"]}),
            }
    return results


if __name__ == "__main__":
    assert frame_number("frame_000123.PNG") == 123
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
