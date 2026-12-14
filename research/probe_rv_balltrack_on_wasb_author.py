"""Fixed cross-author probe for RacketVision BallTrack on public WASB clips."""

import csv
import glob
import importlib.util
import json
import sys
from collections import Counter
from math import dist
from pathlib import Path

import numpy as np

SOURCE = Path("local/data/public_data/tools/racketvision_code_c44af2a_20260924/RacketVision-c44af2a08524d3cb54d818f19686f4cdea4d2793/source")
WEIGHT = Path("local/data/public_data/downloads/racketvision_official_models_20260924/checkpoints/balltrack_best.pth")
ROOT = Path("local/research/WASB_BADMINTON_DEV_20261003")
OUT = Path("local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004")
CASES = (("match7", "1_02_01"), ("match10", "1_03_01"))

sys.path.insert(0, str(SOURCE / "BallTrack"))
spec = importlib.util.spec_from_file_location("create_median", SOURCE / "DataPreprocess/create_median.py")
median_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(median_module)
from inference import BallInferencer  # noqa: E402


def main():
    model = BallInferencer(str(SOURCE / "BallTrack/configs/tracknetv3_base.py"), str(WEIGHT), device="cuda", thre=0.5, batchsize=2)
    report = {"protocol": "Public WASB author badminton continuous clips, fixed RacketVision BallTrack weight/inference, 100-frame clip median, training-aligned one-frame output correction; strict original-image <4px five classes; WASB 0.3 precomputed. Two independent matches, exploratory cross-author.", "matches": {}}
    for match, clip in CASES:
        folder = ROOT / "datasets/badminton" / match
        images = sorted(glob.glob(str(folder / "frame" / clip / "*.png")))
        labels = list(csv.DictReader((folder / "csv" / f"{clip}_ball.csv").open(encoding="utf-8-sig")))
        assert len(images) == len(labels)
        pred_path = OUT / f"{match}_{clip}_balltrack_aligned.csv"
        median_path = OUT / f"{match}_{clip}_median100.npz"
        if not pred_path.exists():
            if not median_path.exists():
                median = median_module.compute_median_from_frames(str(folder / "frame" / clip), max_frames=100, img_format="png")
                np.savez(median_path, median=median)
            raw = model(images + [images[-1]], str(median_path))
            balltrack = [{**r, "Frame": r["Frame"] - 1} for r in raw[1:]]
            with pred_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=("Frame", "X", "Y", "Visibility", "Confidence"))
                writer.writeheader()
                writer.writerows(balltrack)
        else:
            balltrack = list(csv.DictReader(pred_path.open(encoding="utf-8-sig")))
        assert len(balltrack) == len(labels)
        wasb_file = ROOT / f"{match}_{'clip1' if match == 'match7' else 'full'}_thr03_predictions.json"
        wasb = json.loads(wasb_file.read_text(encoding="utf-8"))
        assert len(wasb) >= len(labels)
        scores = {"balltrack": Counter(), "wasb03": Counter()}
        # The cached WASB full pass omits this clip's last frame; the next
        # record belongs to the following clip. Use the 579 common frames.
        common = len(labels) - (1 if match == "match10" else 0)
        for index, (label, b) in enumerate(zip(labels[:common], balltrack[:common])):
            assert int(label["Frame"]) == index == int(b["Frame"])
            gt = (float(label["X"]), float(label["Y"])) if int(label["Visibility"]) else None
            assert wasb[index]["gt_xy"] == (list(gt) if gt else None)
            choices = {"balltrack": (float(b["X"]), float(b["Y"])) if int(b["Visibility"]) else None,
                       "wasb03": wasb[index]["pred_xy"]}
            for name, point in choices.items():
                if gt is None:
                    scores[name]["tn" if point is None else "fp2"] += 1
                else:
                    scores[name]["fn" if point is None else ("tp" if dist(gt, point) < 4 else "fp1")] += 1
        report["matches"][match] = {"clip": clip, "frames": common, "scoring_exception": "match10 last video frame omitted by cached WASB predictions" if match == "match10" else None, "scores": {}}
        for name, counts in scores.items():
            tp = counts["tp"]
            report["matches"][match]["scores"][name] = {"counts": dict(counts), "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}
        print(match, report["matches"][match], flush=True)
    out = OUT / "balltrack_cross_author_two_match_probe.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
