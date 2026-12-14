"""Score the published TOTNet badminton checkpoint on public RacketVision val clips."""

import csv
import importlib.util
import json
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path("local/workspace/research_tmp/totnet_audit")
DATA = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton")
OUT = ROOT / "totnet_racketvision_five_match.json"
MATCHES = (144, 151, 153, 154, 173)
MEAN = np.array((0.485, 0.456, 0.406)).reshape(1, 1, 3)
STD = np.array((0.229, 0.224, 0.225)).reshape(1, 1, 3)


def main():
    import sys

    sys.path.insert(0, str(ROOT / "vendor"))
    weight = next((ROOT / "weights").rglob("*best.pth"))
    saved = torch.load(weight, map_location="cpu", weights_only=False)
    config = saved["configs"]
    assert (config.model_choice, config.dataset_choice, config.num_frames, config.img_size) == (
        "TOTNet", "badminton", 5, [288, 512]
    )
    config.device = torch.device("cuda")
    spec = importlib.util.spec_from_file_location("totnet", ROOT / "src/model/TOTNet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.build_motion_model_light(config)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()

    report = {"protocol": "Published badminton TOTNet best weight, official 5 past/current BGR frames, 288x512 LANCZOS4/ImageNet normalization, argmax, original-image strict <4px five classes; sparse public RacketVision val Frame=f, match unit; exploratory near-neighbor", "matches": {}}
    for number in MATCHES:
        name = f"match{number}_000"
        rows = list(csv.DictReader((DATA / "labels" / f"{name}_ball.csv").open(newline="")))
        targets = {int(row["Frame"]): row for row in rows}
        assert len(rows) == len(targets) == 50 and min(targets) >= 4
        cap = cv2.VideoCapture(str(DATA / "videos" / f"{name}.mp4"))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = deque(maxlen=5)
        preds = {}
        index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Official Badminton_Dataset reads BGR with cv2.imread and keeps that order.
                small = cv2.resize(frame, (512, 288), interpolation=cv2.INTER_LANCZOS4)
                frames.append(((small / 255.0) - MEAN) / STD)
                if index in targets:
                    assert len(frames) == 5
                    array = np.stack(frames).transpose(0, 3, 1, 2)
                    tensor = torch.from_numpy(array).float().unsqueeze(0).to(config.device)
                    with torch.inference_mode():
                        heat = model(tensor).reshape(-1)
                    peak = int(heat.argmax().item())
                    x = (peak % 512) * width / 512
                    y = (peak // 512) * height / 288
                    preds[index] = (x, y)
                index += 1
        finally:
            cap.release()
        assert set(preds) == set(targets), (name, len(preds), len(targets))
        counts = Counter()
        for frame, row in targets.items():
            gt = None if int(row["Visibility"]) == 0 else (float(row["X"]), float(row["Y"]))
            pred = preds[frame]
            visible = pred != (0.0, 0.0)
            if gt is None:
                counts["fp2" if visible else "tn"] += 1
            elif not visible:
                counts["fn"] += 1
            elif np.hypot(pred[0] - gt[0], pred[1] - gt[1]) < 4:
                counts["tp"] += 1
            else:
                counts["fp1"] += 1
        tp = counts["tp"]
        f1 = 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])
        report["matches"][name] = {"video_frames": index, "labels": len(rows), "counts": dict(counts), "f1": f1,
                                   "predictions": {str(k): v for k, v in sorted(preds.items())}}
        print(name, round(f1, 6), dict(counts), flush=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
