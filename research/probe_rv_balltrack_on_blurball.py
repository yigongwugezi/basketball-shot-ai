"""Fixed third-author probe: RacketVision BallTrack on public BlurBall games."""

import csv
import glob
import importlib.util
import json
import sys
import zipfile
from collections import Counter
from functools import lru_cache
from io import StringIO
from math import dist
from pathlib import Path

import cv2
import numpy as np

SOURCE = Path("local/data/public_data/tools/racketvision_code_c44af2a_20260924/RacketVision-c44af2a08524d3cb54d818f19686f4cdea4d2793/source")
WEIGHT = Path("local/data/public_data/downloads/racketvision_official_models_20260924/checkpoints/balltrack_best.pth")
DATA = Path("local/data/public_data/downloads/blurball_public_audit_20260928")
OUT = Path("local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004/blurball")
GAMES = (22, 23)

sys.path.insert(0, str(SOURCE / "BallTrack"))
spec = importlib.util.spec_from_file_location("create_median", SOURCE / "DataPreprocess/create_median.py")
median_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(median_module)
from inference import BallInferencer  # noqa: E402


class StreamingInferencer(BallInferencer):
    """Read author's resized float32 inputs by index to bound memory."""

    def _load_frames(self, frame_paths):
        first = cv2.imread(frame_paths[0])

        class FrameWindow:
            def __len__(self):
                return len(frame_paths)

            @lru_cache(maxsize=10)
            def read(self, i):
                return cv2.resize(cv2.imread(frame_paths[i]), (self_width, self_height)).astype(np.float32) / 255.0

            def __getitem__(self, indices):
                return np.stack([self.read(int(i)) for i in indices])

        self_width, self_height = self.width, self.height
        return [first], FrameWindow()


def extract_frames(game):
    folder = OUT / f"game{game}_001_frames"
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted(glob.glob(str(folder / "*.jpg")))
    if paths:
        return paths
    cap = cv2.VideoCapture(str(DATA / "test_videos" / str(game) / "001.mp4"))
    paths = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            file = folder / f"{len(paths):05d}.jpg"
            assert cv2.imwrite(str(file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(str(file))
    finally:
        cap.release()
    return paths


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    infer = StreamingInferencer(str(SOURCE / "BallTrack/configs/tracknetv3_base.py"), str(WEIGHT), device="cuda", thre=0.5, batchsize=2)
    report = {"protocol": "Public BlurBall midpoint convention, game22/001 and game23/001; full original video, author WASB midpoint released predictions, RV BallTrack fixed weight/official inferencer with 100-frame clip median and training-defined one-frame alignment; strict original-image <4px five classes, game unit.", "games": {}}
    with zipfile.ZipFile(DATA / "all_csv_midpoint_annotations.zip") as archive:
        for game in GAMES:
            frames = extract_frames(game)
            labels = list(csv.DictReader(StringIO(archive.read(f"all_csv_annotations/{game}_csv_001.csv").decode("utf-8-sig"))))
            assert len(frames) == len(labels)
            median_file = OUT / f"game{game}_001_median100.npz"
            if not median_file.exists():
                median = median_module.compute_median_from_frames(str(Path(frames[0]).parent), max_frames=100, img_format="jpg")
                np.savez(median_file, median=median)
            raw = infer(frames + [frames[-1]], str(median_file))
            ball = [{**row, "Frame": row["Frame"] - 1} for row in raw[1:]]
            assert len(ball) == len(labels)
            csv_file = OUT / f"game{game}_001_balltrack_aligned.csv"
            with csv_file.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=("Frame", "X", "Y", "Visibility", "Confidence"))
                writer.writeheader()
                writer.writerows(ball)
            wasb = json.loads((DATA / "predictions" / f"wasb_midpoint_best_{game}_001.json").read_text())
            assert len(wasb) == len(labels)
            counts = {"balltrack": Counter(), "wasb_midpoint": Counter()}
            for i, (gt_row, b) in enumerate(zip(labels, ball)):
                assert int(gt_row["Frame"]) == i == b["Frame"]
                gt = (float(gt_row["X"]), float(gt_row["Y"])) if int(gt_row["Visibility"]) else None
                w = wasb[f"{i:05d}"]
                points = {"balltrack": (float(b["X"]), float(b["Y"])) if b["Visibility"] else None,
                          "wasb_midpoint": (float(w["x"]), float(w["y"])) if w["visi"] else None}
                for name, point in points.items():
                    if gt is None:
                        counts[name]["tn" if point is None else "fp2"] += 1
                    else:
                        counts[name]["fn" if point is None else ("tp" if dist(gt, point) < 4 else "fp1")] += 1
            report["games"][str(game)] = {"frames": len(labels), "scores": {}}
            for name, c in counts.items():
                tp = c["tp"]
                report["games"][str(game)]["scores"][name] = {"counts": dict(c), "f1": 2 * tp / (2 * tp + c["fp1"] + c["fp2"] + c["fn"])}
            print(game, report["games"][str(game)], flush=True)
    out = OUT / "two_game_balltrack_vs_wasb_midpoint.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
