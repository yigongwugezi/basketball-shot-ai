"""Frozen BallTrack diagnostic on public TrackNet tennis contact frames."""

import csv
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS


ARCHIVE = Path(r"local/experiments/tracknet_tennis_kaggle_public/archive.zip")
OUTPUT = Path(r"local/experiments/tracknet_tennis_kaggle_public/balltrack_contact_diagnostic.json")
OFFICIAL = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack")


def main():
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - registers the official model

    torch.set_num_threads(4)
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    network = MODELS.build(cfg.model).cuda().eval()
    checkpoint = torch.load(OFFICIAL / "checkpoints/balltrack_state_dict_only.pth", map_location="cpu", weights_only=True)
    network.load_state_dict(checkpoint["state_dict"])
    results = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        labels = sorted(name for name in names if name.endswith("Label.csv"))
        for label in labels:
            folder = label.rsplit("/", 1)[0]
            rows = list(csv.DictReader(io.TextIOWrapper(archive.open(label), encoding="utf-8-sig")))
            image_names = sorted(name for name in names if name.startswith(folder + "/") and name.endswith(".jpg"))
            frames = []
            for name in image_names:
                image = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                assert image is not None, name
                frames.append(cv2.resize(image, (cfg.width, cfg.height)))
            assert len(frames) == len(rows), (label, len(frames), len(rows))
            median = np.median(np.stack(frames[::5]), axis=0).astype(np.float32) / 255
            for row in rows:
                if row["status"] != "1":
                    continue
                frame = int(Path(row["file name"]).stem)
                indices = [max(0, frame - 3 + j) for j in range(4)]
                stack = np.concatenate([median[None], np.stack([frames[j].astype(np.float32) / 255 for j in indices])])
                tensor = torch.from_numpy(stack.transpose(0, 3, 1, 2).reshape(1, 15, cfg.height, cfg.width)).cuda()
                with torch.inference_mode():
                    heatmap = network.forward(frames=tensor)[0][0, 0].float().cpu().numpy()
                mask = (heatmap > 0.5).astype(np.uint8)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    x, y, w, h = max((cv2.boundingRect(c) for c in contours), key=lambda box: box[2] * box[3])
                    px, py = (x + w / 2) * 1280 / cfg.width, (y + h / 2) * 720 / cfg.height
                else:
                    px = py = None
                gt_x = float(row["x-coordinate"]) if row["x-coordinate"] else None
                gt_y = float(row["y-coordinate"]) if row["y-coordinate"] else None
                error = float(np.hypot(px - gt_x, py - gt_y)) if px is not None and gt_x is not None else None
                results.append({"game": folder.split("/")[1], "clip": folder.split("/")[2], "frame": frame,
                                "visibility": int(row["visibility"]), "gt_x": gt_x, "gt_y": gt_y,
                                "pred_x": px, "pred_y": py, "error_px": error, "heatmap_max": float(heatmap.max())})
            print(folder, len(results), flush=True)
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    by_game = defaultdict(Counter)
    for row in results:
        counts = by_game[row["game"]]
        counts["events"] += 1
        counts[f"vc{row['visibility']}"] += 1
        counts["reports"] += row["pred_x"] is not None
        counts[f"vc{row['visibility']}_reports"] += row["pred_x"] is not None
        if row["visibility"] in (1, 2):
            counts["visible_correct10"] += row["error_px"] is not None and row["error_px"] <= 10
    print(json.dumps({game: dict(counts) for game, counts in sorted(by_game.items())}, indent=2))


if __name__ == "__main__":
    main()
