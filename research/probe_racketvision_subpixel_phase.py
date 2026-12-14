"""Probe BallTrack consistency under 1/2/4-pixel shifts on its 512x288 input grid."""

import csv
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


HERE = Path(__file__).parent
OFFICIAL = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack")
WEIGHTS = OFFICIAL / "checkpoints/balltrack_state_dict_only.pth"
QA_FILES = ("racketvision_balltrack_official_val_qa_2026-09-21.json",
            "racketvision_balltrack_official_val_expansion_qa_2026-09-21.json")
BASE_FILES = ("racketvision_balltrack_official_val_probe_2026-09-21.json",
              "racketvision_balltrack_official_val_expansion_2026-09-21.json")
OUT = HERE / "racketvision_balltrack_subpixel_phase_2026-09-22.json"
SHIFTS = ((1, 0), (2, 0), (4, 0), (0, 1), (0, 2), (0, 4))
WIDTH, HEIGHT = 512, 288


def decode(heatmap, width, height):
    mask = (heatmap > .5).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    x, y, w, h = max((cv2.boundingRect(c) for c in contours), key=lambda r: r[2] * r[3])
    return (x + w / 2) * width / heatmap.shape[1], (y + h / 2) * height / heatmap.shape[0]


def summarize(rows):
    visible = [r for r in rows if r["gt_visibility"] == 1]
    paired = [r for r in visible if r["baseline_x"] is not None and r["pred_x"] is not None]
    consistency = [r["consistency_error_px"] for r in paired]
    return {
        "visible": len(visible),
        "paired_detected": len(paired),
        "baseline_detected_shift_missing": sum(r["baseline_x"] is not None and r["pred_x"] is None for r in visible),
        "baseline_missing_shift_detected": sum(r["baseline_x"] is None and r["pred_x"] is not None for r in visible),
        "shifted_within_10px": sum(r["error_px"] is not None and r["error_px"] <= 10 for r in visible),
        "breaks_10px": sum(r["baseline_error_px"] is not None and r["baseline_error_px"] <= 10 and
                           (r["error_px"] is None or r["error_px"] > 10) for r in visible),
        "fixes_10px": sum((r["baseline_error_px"] is None or r["baseline_error_px"] > 10) and
                          r["error_px"] is not None and r["error_px"] <= 10 for r in visible),
        "median_consistency_error_px": statistics.median(consistency) if consistency else None,
        "p95_consistency_error_px": float(np.percentile(consistency, 95)) if consistency else None,
        "max_consistency_error_px": max(consistency) if consistency else None,
    }


def main():
    sys.path.insert(0, str(OFFICIAL))
    from model.tracknet_v3 import TrackNet

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = TrackNet(in_dim=15, out_dim=4, mixup=True, alpha=.5, last_only=True).eval().to(device)
    network.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True)["state_dict"])
    baseline = {(s["sport"], s["match"], s["rally"], r["frame"]): r
                for name in BASE_FILES for s in json.loads((HERE / name).read_text(encoding="utf-8"))
                for r in s["predictions"]}
    samples = [s for name in QA_FILES
               for s in json.loads((HERE / name).read_text(encoding="utf-8"))["samples"]]
    output = []
    for sample in samples:
        cap = cv2.VideoCapture(sample["cached_path"])
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(frame, (WIDTH, HEIGHT)))
        cap.release()
        median = np.median(np.stack(frames[::5]), axis=0).astype(np.float32) / 255
        with Path(sample["label_path"]).open(encoding="utf-8") as handle:
            labels = {int(r["Frame"]): r for r in csv.DictReader(handle)}
        rows = []
        for frame_number in sorted(labels):
            indices = [max(0, frame_number - 3 + j) for j in range(4)]
            inputs = []
            for dx, dy in SHIFTS:
                matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = [cv2.warpAffine(image, matrix, (WIDTH, HEIGHT),
                                          borderMode=cv2.BORDER_REFLECT_101) for image in [median, *(frames[j].astype(np.float32) / 255 for j in indices)]]
                inputs.append(np.concatenate([shifted[0][None], np.stack(shifted[1:])], axis=0)
                              .transpose(0, 3, 1, 2).reshape(15, HEIGHT, WIDTH))
            heatmaps = []
            with torch.inference_mode():
                for start in range(0, len(inputs), 2):
                    batch = torch.from_numpy(np.stack(inputs[start:start + 2])).to(device)
                    heatmaps.extend(network.forward(frames=batch)[0][:, 0].cpu().numpy())
            label = labels[frame_number]
            base = baseline[(sample["sport"], sample["match"], sample["rally"], frame_number)]
            for (dx, dy), heatmap in zip(SHIFTS, heatmaps):
                px, py = decode(heatmap, sample["width"], sample["height"])
                sx, sy = dx * sample["width"] / WIDTH, dy * sample["height"] / HEIGHT
                px_back, py_back = (px - sx, py - sy) if px is not None else (None, None)
                error = (float(np.hypot(px_back - float(label["X"]), py_back - float(label["Y"])))
                         if px is not None and label["Visibility"] == "1" else None)
                consistency = (float(np.hypot(px_back - base["pred_x"], py_back - base["pred_y"]))
                               if px is not None and base["pred_x"] is not None else None)
                rows.append({"frame": frame_number, "shift_input_px": [dx, dy],
                             "shift_original_px": [sx, sy], "gt_visibility": int(label["Visibility"]),
                             "pred_x": px, "pred_y": py, "error_px": error,
                             "baseline_x": base["pred_x"], "baseline_y": base["pred_y"],
                             "baseline_error_px": base["error_px"],
                             "consistency_error_px": consistency, "heatmap_max": float(heatmap.max())})
        by_shift = [{"shift_input_px": list(shift), **summarize([r for r in rows if tuple(r["shift_input_px"]) == shift])}
                    for shift in SHIFTS]
        output.append({"sport": sample["sport"], "match": sample["match"], "rally": sample["rally"],
                       "rows": rows, "summary_by_shift": by_shift})
        OUT.write_text(json.dumps({"device": device, "sources": output}, indent=2) + "\n", encoding="utf-8")
        print(sample["sport"], sample["match"], json.dumps(by_shift), flush=True)


if __name__ == "__main__":
    main()
