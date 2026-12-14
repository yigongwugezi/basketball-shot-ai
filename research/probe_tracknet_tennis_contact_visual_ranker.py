"""One frozen leave-one-game-out visual ranker probe for contact candidates."""

import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(r"local/experiments/tracknet_tennis_kaggle_public")
ROWS = ROOT / "balltrack_contact_diagnostic.json"
ARCHIVE = ROOT / "archive.zip"
OUTPUT = ROOT / "visual_ranker_contact_probe.json"


def features_from_patches(patches, cx, cy, heatmap_max):
    gray = [cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) for patch in patches]
    inner = gray[2][max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4]
    temporal = np.median(np.stack([gray[i] for i in (0, 1, 3, 4)]), axis=0)
    residual = np.abs(gray[2] - temporal)
    hsv = cv2.cvtColor(patches[2], cv2.COLOR_BGR2HSV)
    saturation = hsv[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4, 1]
    return [heatmap_max, float(inner.mean() / 255), float(inner.std() / 255),
            float(abs(inner.mean() - gray[2].mean()) / 255),
            float(residual.mean() / 255), float(residual.max() / 255),
            float(saturation.mean() / 255)]


def main():
    candidates = [row for row in json.loads(ROWS.read_text()) if row["pred_x"] is not None]
    assert len(candidates) == 468
    with zipfile.ZipFile(ARCHIVE) as archive:
        maxframe = {}
        for name in archive.namelist():
            if name.endswith(".jpg"):
                folder, filename = name.rsplit("/", 1)
                maxframe[folder] = max(maxframe.get(folder, -1), int(Path(filename).stem))
        for row in candidates:
            folder = f"Dataset/{row['game']}/{row['clip']}"
            frame = row["frame"]
            x, y = round(row["pred_x"]), round(row["pred_y"])
            x0, x1 = max(0, x - 10), min(1280, x + 11)
            y0, y1 = max(0, y - 10), min(720, y + 11)
            patches = []
            for delta in (-2, -1, 0, 1, 2):
                index = min(max(frame + delta, 0), maxframe[folder])
                name = f"{folder}/{index:04d}.jpg"
                image = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                assert image is not None and image.shape[:2] == (720, 1280), name
                patches.append(image[y0:y1, x0:x1])
            cy, cx = y - y0, x - x0
            row["features"] = features_from_patches(patches, cx, cy, row["heatmap_max"])
            row["correct10"] = row["visibility"] in (1, 2) and row["error_px"] <= 10
    games = sorted({row["game"] for row in candidates}, key=lambda name: int(name[4:]))
    for game in games:
        train = [row for row in candidates if row["game"] != game]
        test = [row for row in candidates if row["game"] == game]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=500))
        model.fit([row["features"] for row in train], [row["correct10"] for row in train])
        for row, score in zip(test, model.predict_proba([row["features"] for row in test])[:, 1]):
            row["visual_ranker_score"] = float(score)
    summary = {}
    for fraction in (0.5, 0.75):
        per_game = {}
        for game in games:
            subset = [row for row in candidates if row["game"] == game]
            k = math.floor(len(subset) * fraction + 0.5)
            baseline = sorted(subset, key=lambda row: row["heatmap_max"], reverse=True)[:k]
            visual = sorted(subset, key=lambda row: row["visual_ranker_score"], reverse=True)[:k]
            per_game[game] = {"k": k, "heatmap_correct10": sum(row["correct10"] for row in baseline),
                              "visual_correct10": sum(row["correct10"] for row in visual),
                              "heatmap_vc3": sum(row["visibility"] == 3 for row in baseline),
                              "visual_vc3": sum(row["visibility"] == 3 for row in visual)}
        summary[str(fraction)] = {"per_game": per_game,
                                  "heatmap_correct10": sum(x["heatmap_correct10"] for x in per_game.values()),
                                  "visual_correct10": sum(x["visual_correct10"] for x in per_game.values()),
                                  "heatmap_vc3": sum(x["heatmap_vc3"] for x in per_game.values()),
                                  "visual_vc3": sum(x["visual_vc3"] for x in per_game.values())}
    OUTPUT.write_text(json.dumps({"summary": summary, "candidates": candidates}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
