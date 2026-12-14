"""Probe RacketVision's released BallTrack weight on five public val clips."""

import csv
import glob
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

SOURCE = Path("local/data/public_data/tools/racketvision_code_c44af2a_20260924/RacketVision-c44af2a08524d3cb54d818f19686f4cdea4d2793/source")
WEIGHT = Path("local/data/public_data/downloads/racketvision_official_models_20260924/checkpoints/balltrack_best.pth")
VIDEOS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/videos")
WASB_FRAMES = Path("local/data/experiments/RACKETVISION_WASB_PUBLIC_VAL_20261004/rv_val_badminton/frame")
OUT = Path("local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004")
CLIPS = ("match144_000", "match151_000", "match153_000", "match154_000", "match173_000")

sys.path.insert(0, str(SOURCE / "BallTrack"))
spec = importlib.util.spec_from_file_location("create_median", SOURCE / "DataPreprocess/create_median.py")
median_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(median_module)
from inference import BallInferencer  # noqa: E402


def frames_for(clip):
    existing = sorted(glob.glob(str(WASB_FRAMES / clip / "*.png")))
    if existing:
        return existing, "png"
    dest = OUT / "frames" / clip
    dest.mkdir(parents=True, exist_ok=True)
    prior = sorted(glob.glob(str(dest / "*.jpg")))
    if prior:
        return prior, "jpg"
    video = cv2.VideoCapture(str(VIDEOS / f"{clip}.mp4"))
    paths = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            path = dest / f"{len(paths):04d}.jpg"
            assert cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(str(path))
    finally:
        video.release()
    return paths, "jpg"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    infer = BallInferencer(str(SOURCE / "BallTrack/configs/tracknetv3_base.py"), str(WEIGHT), device="cuda", thre=0.5, batchsize=2)
    for clip in CLIPS:
        output = OUT / f"{clip}_balltrack_aligned.csv"
        if output.exists():
            print(f"skip {clip}: existing output", flush=True)
            continue
        paths, fmt = frames_for(clip)
        assert len(paths) in (249, 250), (clip, len(paths))
        median = OUT / f"{clip}_median100.npz"
        if not median.exists():
            background = median_module.compute_median_from_frames(str(Path(paths[0]).parent), max_frames=100, img_format=fmt)
            np.savez(median, median=background)
        # Official inference uses frames[i-4:i] for output i, while training
        # targets the final input frame. Duplicate the last path for its target.
        raw = infer(paths + [paths[-1]], str(median))
        assert len(raw) == len(paths) + 1
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=("Frame", "X", "Y", "Visibility", "Confidence"))
            writer.writeheader()
            writer.writerows({**row, "Frame": row["Frame"] - 1} for row in raw[1:])
        print(f"{clip}: {len(paths)} frames -> {output}", flush=True)


if __name__ == "__main__":
    main()
