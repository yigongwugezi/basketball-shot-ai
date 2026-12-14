"""Build a zero-manual-label corruption pilot from official RacketVision val clips."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"local/data/public_data/downloads/racketvision_balltrack_val")
OUT = Path(r"local/experiments/selective_localization_corruption_pilot_v0_1")
REPORT = Path(__file__).with_name("selective_localization_corruption_pilot_2026-09-27.json")
VARIANTS = ("clean", "inpaint_occlusion", "defocus_blur", "low_quality", "out_of_view")


def corrupt(image, xy, kind):
    h, w = image.shape[:2]
    x, y = map(int, xy)
    if kind == "clean":
        return image.copy()
    if kind == "inpaint_occlusion":
        radius = max(12, round(min(h, w) * 0.015))
        mask = np.zeros((h, w), np.uint8)
        cv2.circle(mask, (x, y), radius, 255, -1)
        return cv2.inpaint(image, mask, 5, cv2.INPAINT_TELEA)
    if kind == "defocus_blur":
        return cv2.GaussianBlur(image, (21, 21), 4)
    if kind == "low_quality":
        small = cv2.resize(image, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 20])
        assert ok
        return cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "out_of_view":
        dx = -(x + 24) if x < w / 2 else w - x + 24
        return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, 0]]), (w, h),
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    raise ValueError(kind)


def crop(image, xy, radius=96):
    x, y = map(int, xy)
    padded = cv2.copyMakeBorder(image, radius, radius, radius, radius,
                                cv2.BORDER_CONSTANT, value=(20, 20, 20))
    patch = padded[y:y + 2 * radius, x:x + 2 * radius]
    return cv2.resize(patch, (256, 256), interpolation=cv2.INTER_NEAREST)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": REPORT.name,
        "dataset": "RacketVision",
        "dataset_revision": "85157ca21faa2abca96d837dd2b963738029bcc8",
        "official_split": "val",
        "purpose": "corruption design and implementation QA only; never final test",
        "new_human_labels": 0,
        "variant_semantics": {
            "clean": {"binary_observability_target": None, "location_error_scored": True},
            "inpaint_occlusion": {"binary_observability_target": None, "location_error_scored": True},
            "defocus_blur": {"binary_observability_target": None, "location_error_scored": True},
            "low_quality": {"binary_observability_target": None, "location_error_scored": True},
            "out_of_view": {"binary_observability_target": "ABSTAIN", "location_error_scored": False},
        },
        "samples": [],
    }
    for sport in ("badminton", "tabletennis", "tennis"):
        rows, panels = [], []
        labels = sorted((ROOT / sport / "labels").glob("*_ball.csv"))
        assert len(labels) == 5, (sport, len(labels))
        for label in labels:
            visible = [row for row in csv.DictReader(label.open(encoding="utf-8-sig"))
                       if int(row["Visibility"]) == 1]
            assert visible
            chosen = visible[len(visible) // 2]
            frame_number = int(chosen["Frame"])
            xy = [int(chosen["X"]), int(chosen["Y"])]
            video = ROOT / sport / "videos" / label.name.removesuffix("_ball.csv").__add__(".mp4")
            assert video.is_file()
            cap = cv2.VideoCapture(str(video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, image = cap.read()
            cap.release()
            assert ok and 0 <= xy[0] < image.shape[1] and 0 <= xy[1] < image.shape[0]
            variants, variant_hashes = [], {}
            for kind in VARIANTS:
                changed = corrupt(image, xy, kind)
                variants.append(crop(changed, xy))
                variant_hashes[kind] = hashlib.sha256(changed.tobytes()).hexdigest()
            strip = np.hstack(variants)
            cv2.putText(strip, f"{label.stem} frame {frame_number}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
            panels.append(strip)
            rows.append({"sport": sport, "video": str(video), "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                         "label": str(label), "frame": frame_number, "human_xy": xy,
                         "decoded_width": image.shape[1], "decoded_height": image.shape[0],
                         "variant_pixel_sha256": variant_hashes})
        header = np.zeros((42, 256 * len(VARIANTS), 3), np.uint8)
        for i, name in enumerate(VARIANTS):
            cv2.putText(header, name, (i * 256 + 8, 27), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (255, 255, 255), 1)
        figure = OUT / f"{sport}_qa.png"
        assert cv2.imwrite(str(figure), np.vstack([header, *panels]))
        report["samples"].extend(rows)
    assert len(report["samples"]) == 15
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"samples": len(report["samples"]), "variants": len(VARIANTS),
                      "figures": 3, "output_bytes": sum(p.stat().st_size for p in OUT.glob("*"))}))


if __name__ == "__main__":
    main()
