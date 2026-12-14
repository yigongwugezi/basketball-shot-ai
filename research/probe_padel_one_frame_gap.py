"""Fixed, no-fit one-frame ball gap baselines on PadelTracker100 labels."""

import json
import math
import zipfile
from collections import defaultdict
from statistics import mean, median

from audit_padeltracker100 import ZIP, frame_number


def evaluate(points):
    errors = defaultdict(list)
    for t in sorted(points):
        if not all(t + offset in points for offset in (-2, -1, 1)):
            continue
        a, b, target, d = (points[t + offset] for offset in (-2, -1, 0, 1))
        estimates = {
            "persistence": b,
            "constant_velocity": tuple(2 * b[i] - a[i] for i in (0, 1)),
            "two_sided_linear": tuple((b[i] + d[i]) / 2 for i in (0, 1)),
        }
        for method, xy in estimates.items():
            errors[method].append(math.dist(xy, target))
    return errors


def probe():
    output = {}
    with zipfile.ZipFile(ZIP) as archive:
        for name in ("2022_BCN_FinalF_1", "2022_BCN_FinalM_1"):
            data = json.loads(archive.read(f"{name}_ball.json"))
            frames = {image["id"]: frame_number(image["file_name"]) for image in data["images"]}
            boxes = defaultdict(list)
            for annotation in data["annotations"]:
                x, y, w, h = annotation["bbox"]
                boxes[frames[annotation["image_id"]]].append((x + w / 2, y + h / 2))
            points = {frame: xy[0] for frame, xy in boxes.items() if len(xy) == 1}
            errors = evaluate(points)
            output[name] = {
                "unique_ball_frames": len(points),
                "evaluable_hidden_frames": len(errors["persistence"]),
                "mean_error_px": {key: round(mean(values), 3) for key, values in errors.items()},
                "median_error_px": {key: round(median(values), 3) for key, values in errors.items()},
            }
    return output


if __name__ == "__main__":
    check = evaluate({0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0)})
    assert check["persistence"] == [1.0] and check["two_sided_linear"] == [0.0]
    print(json.dumps(probe(), ensure_ascii=False, indent=2))
