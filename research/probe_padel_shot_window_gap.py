"""Three-frame oracle-gap errors inside labeled Padel shot/non-shot windows."""

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from statistics import mean, median

from audit_padeltracker100 import ZIP, frame_number
from probe_padel_gap_lengths import predict


def probe():
    result = {}
    length = 3
    with zipfile.ZipFile(ZIP) as archive:
        for name in ("2022_BCN_FinalF_1", "2022_BCN_FinalM_1"):
            data = json.loads(archive.read(f"{name}_ball.json"))
            images = {image["id"]: frame_number(image["file_name"]) for image in data["images"]}
            boxes = defaultdict(list)
            for annotation in data["annotations"]:
                x, y, w, h = annotation["bbox"]
                boxes[images[annotation["image_id"]]].append((x + w / 2, y + h / 2))
            points = {frame: xy[0] for frame, xy in boxes.items() if len(xy) == 1}
            shot_rows = csv.DictReader(io.StringIO(archive.read(f"{name}_shots.csv").decode("utf-8-sig")), delimiter=";")
            shot = {frame_number(row["file_name"]): row["has_shot"] == "1" for row in shot_rows}
            errors = defaultdict(lambda: defaultdict(list))
            speeds = defaultdict(list)
            for start in sorted(points):
                needed = range(start - 2, start + length + 2)
                if not all(frame in points and frame in shot for frame in needed):
                    continue
                label = "shot_window" if any(shot[frame] for frame in range(start, start + length)) else "labeled_non_shot"
                left2, left = points[start - 2], points[start - 1]
                right, right2 = points[start + length], points[start + length + 1]
                speeds[label].append(math.dist(left2, left))
                window = defaultdict(list)
                for j in range(1, length + 1):
                    target = points[start + j - 1]
                    for method, xy in predict(left2, left, right, right2, length, j).items():
                        window[method].append(math.dist(xy, target))
                for method, values in window.items():
                    errors[label][method].append(mean(values))
            result[name] = {
                label: {
                    "windows": len(methods["persistence"]),
                    "pre_gap_speed_median_px_per_frame": round(median(speeds[label]), 3),
                    "mean_error_px": {method: round(mean(values), 3) for method, values in methods.items()},
                }
                for label, methods in errors.items()
            }
    return result


if __name__ == "__main__":
    assert frame_number("frame_001234.PNG") == 1234
    print(json.dumps(probe(), ensure_ascii=False, indent=2))
