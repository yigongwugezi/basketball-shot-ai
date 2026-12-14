"""Frozen, preregistered current-frame pixel ablation at reported tennis contacts."""

import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS


ROOT = Path(r"local/experiments/tracknet_tennis_kaggle_public")
OFFICIAL = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack")
OUTPUT = ROOT / "contact_counterfactual_7px_v1.json"


def infer(network, stack, width, height):
    tensor = torch.from_numpy(stack.transpose(0, 3, 1, 2).reshape(1, 15, height, width)).cuda()
    with torch.inference_mode():
        return network.forward(frames=tensor)[0][0, 0].float().cpu().numpy()


def replace_patch(stack, median, x, y):
    altered = stack.copy()
    left, right = max(0, x - 3), min(stack.shape[2], x + 4)
    top, bottom = max(0, y - 3), min(stack.shape[1], y + 4)
    altered[4, top:bottom, left:right] = median[top:bottom, left:right]
    return altered


def main():
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401

    torch.set_num_threads(4)
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    network = MODELS.build(cfg.model).cuda().eval()
    state = torch.load(OFFICIAL / "checkpoints/balltrack_state_dict_only.pth", map_location="cpu", weights_only=True)
    network.load_state_dict(state["state_dict"])
    prior = json.loads((ROOT / "balltrack_contact_diagnostic.json").read_text(encoding="utf-8"))
    reported = {(r["game"], r["clip"], r["frame"]): r for r in prior if r["pred_x"] is not None}
    rows_out = []
    with zipfile.ZipFile(ROOT / "archive.zip") as archive:
        names = set(archive.namelist())
        for label in sorted(n for n in names if n.endswith("Label.csv")):
            folder = label.rsplit("/", 1)[0]
            game, clip = folder.split("/")[1:3]
            rows = list(csv.DictReader(io.TextIOWrapper(archive.open(label), encoding="utf-8-sig")))
            selected = [(int(Path(r["file name"]).stem), r) for r in rows
                        if r["status"] == "1" and (game, clip, int(Path(r["file name"]).stem)) in reported]
            if not selected:
                continue
            image_names = sorted(n for n in names if n.startswith(folder + "/") and n.endswith(".jpg"))
            frames = [cv2.resize(cv2.imdecode(np.frombuffer(archive.read(n), np.uint8), cv2.IMREAD_COLOR),
                                 (cfg.width, cfg.height)) for n in image_names]
            assert len(frames) == len(rows), (label, len(frames), len(rows))
            median = np.median(np.stack(frames[::5]), axis=0).astype(np.float32) / 255
            for frame, row in selected:
                original = reported[(game, clip, frame)]
                indices = [max(0, frame - 3 + j) for j in range(4)]
                stack = np.concatenate([median[None], np.stack([frames[j].astype(np.float32) / 255
                                                                 for j in indices])])
                x = int(round(original["pred_x"] * cfg.width / 1280))
                y = int(round(original["pred_y"] * cfg.height / 720))
                x, y = np.clip(x, 0, cfg.width - 1), np.clip(y, 0, cfg.height - 1)
                placebo_x = x + 20 if x + 23 < cfg.width else x - 20
                maps = [infer(network, s, cfg.width, cfg.height) for s in
                        (stack, replace_patch(stack, median, x, y),
                         replace_patch(stack, median, placebo_x, y))]
                scores = [float(m[y, x]) for m in maps]
                rows_out.append({"game": game, "clip": clip, "frame": frame,
                                 "visibility": int(row["visibility"]), "error_px": original["error_px"],
                                 "heatmap_scores": scores, "delta_center": scores[0] - scores[1],
                                 "delta_placebo": scores[0] - scores[2],
                                 "contrast": scores[2] - scores[1],
                                 "original_max_diff": float(maps[0].max() - original["heatmap_max"])})
            print(folder, len(rows_out), flush=True)
    assert len(rows_out) == len(reported), (len(rows_out), len(reported))
    OUTPUT.write_text(json.dumps(rows_out, indent=2) + "\n", encoding="utf-8")
    grouped = defaultdict(list)
    for r in rows_out:
        grouped[str(r["visibility"])].append(r)
    for visibility, values in sorted(grouped.items()):
        print(visibility, len(values), "median center/placebo/contrast",
              *(round(float(np.median([r[k] for r in values])), 5)
                for k in ("delta_center", "delta_placebo", "contrast")), flush=True)
    print("max original difference", max(abs(r["original_max_diff"]) for r in rows_out), flush=True)


if __name__ == "__main__":
    main()
