"""Audit how original TrackNet tennis visibility codes affect weak-candidate errors."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


root = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/tennis")
results = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
output = {}
for game in (7, 8, 9, 10):
    name = f"game{game}"
    if game == 7:
        base = json.loads((results / "tennis_game7_thr05_with_predictions.json").read_text())
        weak = json.loads((results / "tennis_game7_thr03_with_predictions.json").read_text())
    else:
        base = json.loads((results / "tennis_full_step3" / "per_frame.json").read_text())
        weak = json.loads((results / "tennis_full_step3" / "heatmap_probe_thr03_with_predictions.json").read_text())

    metadata = []
    spans = []
    for clip in sorted((root / name).iterdir()):
        if not clip.is_dir():
            continue
        frames = sorted(clip.glob("*.jpg"))
        labels = {row["file name"]: row for row in csv.DictReader((clip / "Label.csv").open(encoding="utf-8-sig"))}
        first = len(metadata)
        metadata.extend((clip.name, file.name, labels[file.name]) for file in frames[:len(frames) // 3 * 3])
        spans.append((first, len(metadata)))

    if game != 7:
        full = []
        for other_game in (8, 9, 10):
            for clip in sorted((root / f"game{other_game}").iterdir()):
                if clip.is_dir():
                    frames = list(clip.glob("*.jpg"))
                    full.append((other_game, clip.name, len(frames) // 3 * 3))
        before = sum(n for g, _, n in full if g < game)
        count = len(metadata)
        base = base[before:before + count]
        weak = weak[before:before + count]

    assert len(metadata) == len(base) == len(weak), (name, len(metadata), len(base), len(weak))
    for (_, _, raw), item in zip(metadata, base):
        visible = raw["visibility"] in ("1", "2")
        assert (item["gt_xy"] is not None) == visible
        if visible:
            assert np.linalg.norm(np.array(item["gt_xy"]) -
                                  np.array([float(raw["x-coordinate"]), float(raw["y-coordinate"])])) < 0.01

    weak_indices = {i for i, (old, new) in enumerate(zip(base, weak))
                    if old["pred_xy"] is None and new["pred_xy"] is not None}
    gated_indices = set()
    for first, last in spans:
        for i in range(first, last):
            if i not in weak_indices:
                continue
            left, right = i - 1, i + 1
            while left >= first and base[left]["pred_xy"] is None:
                left -= 1
            while right < last and base[right]["pred_xy"] is None:
                right += 1
            if left < first or right >= last or right - left - 1 > 6:
                continue
            p, q = np.array(base[left]["pred_xy"]), np.array(base[right]["pred_xy"])
            interpolated = p + (q - p) * ((i - left) / (right - left))
            if np.linalg.norm(np.array(weak[i]["pred_xy"]) - interpolated) <= 32:
                gated_indices.add(i)

    def summarise(indices):
        by_visibility = Counter(metadata[i][2]["visibility"] for i in indices)
        pseudo_hit_4px = 0
        for i in indices:
            raw = metadata[i][2]
            if raw["visibility"] == "3" and raw["x-coordinate"] and raw["y-coordinate"]:
                pseudo = np.array([float(raw["x-coordinate"]), float(raw["y-coordinate"])])
                pseudo_hit_4px += int(np.linalg.norm(np.array(weak[i]["pred_xy"]) - pseudo) < 4)
        return {"count": len(indices), "visibility": dict(sorted(by_visibility.items())),
                "vc3_near_pseudo_xy_4px": pseudo_hit_4px}

    output[name] = {"frames": len(base), "weak_candidates": summarise(weak_indices),
                    "gate_accepted": summarise(gated_indices)}

path = Path("local/research/WASB_BADMINTON_DEV_20261003/tennis_visibility3_weak_audit.json")
path.write_text(json.dumps(output, indent=2), encoding="utf-8")
print(json.dumps(output, indent=2))
print("Saved", path)
