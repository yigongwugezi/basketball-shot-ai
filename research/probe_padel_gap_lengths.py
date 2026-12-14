"""Frozen no-fit Padel gap-length and pre-gap speed comparison."""

import json
import math
import zipfile
from collections import defaultdict
from statistics import mean, median

from audit_padeltracker100 import ZIP, frame_number


def predict(left2, left, right, right2, length, j):
    span = length + 1
    u = j / span
    out = {}
    for axis in (0, 1):
        p0, p1 = left[axis], right[axis]
        v0, v1 = p0 - left2[axis], right2[axis] - p1
        out.setdefault("persistence", []).append(p0)
        out.setdefault("constant_velocity", []).append(p0 + j * v0)
        out.setdefault("two_sided_linear", []).append(p0 + u * (p1 - p0))
        out.setdefault("cubic_hermite", []).append(
            (2 * u**3 - 3 * u**2 + 1) * p0
            + (u**3 - 2 * u**2 + u) * span * v0
            + (-2 * u**3 + 3 * u**2) * p1
            + (u**3 - u**2) * span * v1
        )
    return out


def score(points, length):
    windows = []
    for start in sorted(points):
        needed = range(start - 2, start + length + 2)
        if not all(frame in points for frame in needed):
            continue
        left2, left = points[start - 2], points[start - 1]
        right, right2 = points[start + length], points[start + length + 1]
        errors = defaultdict(list)
        for j in range(1, length + 1):
            target = points[start + j - 1]
            for method, xy in predict(left2, left, right, right2, length, j).items():
                errors[method].append(math.dist(xy, target))
        windows.append((math.dist(left2, left), {key: mean(v) for key, v in errors.items()}))
    threshold = median(speed for speed, _ in windows)
    output = {"windows": len(windows), "pre_gap_speed_median_px_per_frame": round(threshold, 3)}
    for label, subset in (
        ("slow", [e for speed, e in windows if speed <= threshold]),
        ("fast", [e for speed, e in windows if speed > threshold]),
        ("all", [e for _, e in windows]),
    ):
        output[label] = {
            "windows": len(subset),
            "mean_error_px": {key: round(mean(e[key] for e in subset), 3) for key in subset[0]},
        }
    return output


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
            output[name] = {str(length): score(points, length) for length in (1, 2, 3, 5)}
    return output


if __name__ == "__main__":
    check = predict((0, 0), (1, 0), (3, 0), (4, 0), 1, 1)
    assert check["two_sided_linear"] == [2.0, 0.0]
    assert check["cubic_hermite"] == [2.0, 0.0]
    print(json.dumps(probe(), ensure_ascii=False, indent=2))
