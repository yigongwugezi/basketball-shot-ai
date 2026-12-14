"""Freeze the tennis ranker and score public badminton contact candidates once."""

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probe_tracknet_tennis_contact_visual_ranker import features_from_patches


HERE = Path(__file__).parent
ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
TENNIS = Path(r"local/experiments/tracknet_tennis_kaggle_public/visual_ranker_contact_probe.json")
OUTPUT = HERE / "tennis_to_public_badminton_contact_ranker_2026-09-24.json"


def rows_from_zip(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def main():
    tennis = json.loads(TENNIS.read_text())["candidates"]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=500))
    model.fit([row["features"] for row in tennis], [row["correct10"] for row in tennis])
    pairs = json.loads((HERE / "public_badminton_hit_pair_audit_2026-09-24.json").read_text())["domains"]
    candidates = []
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
            for item in pairs[domain]["clips"]:
                if not item["hit_file"] or not item["ball_file"]:
                    continue
                match = Path(item["match"]).name
                stem = Path(item["video"]).stem
                video = ROOT / "video_qa" / domain / match / f"{stem}.mp4"
                dense = json.loads(video.with_name(f"{stem}_balltrack.json").read_text())["predictions"]
                hit_frames = {int(row["frame"]) for row in rows_from_zip(archive, item["hit_file"])
                              if int(row["player_hit"]) > 0}
                ball = {int(row["Frame"]): row for row in rows_from_zip(archive, item["ball_file"])}
                capture = cv2.VideoCapture(str(video))
                width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                local = []
                for frame in sorted(hit_frames):
                    pred = dense[frame]
                    if pred["x"] is None:
                        continue
                    gt = ball[frame]
                    px, py = pred["x"] * width / 1920, pred["y"] * height / 1080
                    error = (float(np.hypot(px - float(gt["X"]), py - float(gt["Y"])))
                             if gt["Visibility"] == "1" else None)
                    local.append({"domain": domain, "match": match, "clip": stem, "frame": frame,
                                  "visibility": int(gt["Visibility"]), "heatmap_max": pred["heatmap_max"],
                                  "correct10": error is not None and error <= 10,
                                  "feature_x": round(pred["x"] * 1280 / 1920),
                                  "feature_y": round(pred["y"] * 720 / 1080)})
                needed = {min(max(row["frame"] + delta, 0), len(dense) - 1)
                          for row in local for delta in (-2, -1, 0, 1, 2)}
                frames = {}
                index = 0
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if index in needed:
                        frames[index] = cv2.resize(image, (1280, 720))
                    index += 1
                capture.release()
                assert index == len(dense), (video, index, len(dense))
                for row in local:
                    x, y = row["feature_x"], row["feature_y"]
                    x0, x1 = max(0, x - 10), min(1280, x + 11)
                    y0, y1 = max(0, y - 10), min(720, y + 11)
                    patches = [frames[min(max(row["frame"] + delta, 0), len(dense) - 1)][y0:y1, x0:x1]
                               for delta in (-2, -1, 0, 1, 2)]
                    row["features"] = features_from_patches(patches, x - x0, y - y0, row["heatmap_max"])
                    row["visual_ranker_score"] = float(model.predict_proba([row["features"]])[0, 1])
                candidates.extend(local)
                print(domain, match, stem, len(local), flush=True)
    summary = {}
    groups = sorted({row["match"] for row in candidates})
    for fraction in (0.5, 0.75):
        per_match = {}
        for match in groups:
            subset = [row for row in candidates if row["match"] == match]
            k = math.floor(len(subset) * fraction + 0.5)
            baseline = sorted(subset, key=lambda row: row["heatmap_max"], reverse=True)[:k]
            visual = sorted(subset, key=lambda row: row["visual_ranker_score"], reverse=True)[:k]
            per_match[match] = {"k": k, "heatmap_correct10": sum(row["correct10"] for row in baseline),
                                "visual_correct10": sum(row["correct10"] for row in visual),
                                "heatmap_absent": sum(row["visibility"] == 0 for row in baseline),
                                "visual_absent": sum(row["visibility"] == 0 for row in visual)}
        summary[str(fraction)] = {"per_match": per_match,
                                  "heatmap_correct10": sum(x["heatmap_correct10"] for x in per_match.values()),
                                  "visual_correct10": sum(x["visual_correct10"] for x in per_match.values()),
                                  "heatmap_absent": sum(x["heatmap_absent"] for x in per_match.values()),
                                  "visual_absent": sum(x["visual_absent"] for x in per_match.values())}
    OUTPUT.write_text(json.dumps({"summary": summary, "candidates": candidates}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
