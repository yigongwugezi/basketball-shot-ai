"""Choose a plain coordinate offset on public train matches, then freeze it."""

import csv
import json
import math
from pathlib import Path


ROOT = Path("local/workspace/research_tmp/racketvision_train_probe")
VAL_LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
VAL_PRED = Path("local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004")
OUT = ROOT / "balltrack_train_offset.json"
TRAIN = ("match2_000", "match3_000")
CHECK = ("match4_000", "match144_000", "match151_000", "match153_000", "match154_000", "match173_000")


def read_clip(clip):
    if clip in TRAIN or clip == "match4_000":
        number = clip.split("_")[0]
        label_file = ROOT / "badminton/all" / number / "csv/000_ball.csv"
        pred_file = ROOT / "balltrack" / f"{clip}_balltrack_aligned.csv"
    else:
        label_file = VAL_LABELS / f"{clip}_ball.csv"
        pred_file = VAL_PRED / f"{clip}_balltrack_aligned.csv"
    labels = {int(r["Frame"]): r for r in csv.DictReader(label_file.open(newline=""))}
    preds = {int(r["Frame"]): r for r in csv.DictReader(pred_file.open(newline=""))}
    assert len(labels) == 50 and set(labels) <= set(preds)
    return [(labels[f], preds[f]) for f in sorted(labels)]


def score(rows, dx, dy):
    counts = {k: 0 for k in ("tp", "tn", "fp1", "fp2", "fn")}
    for gt, pred in rows:
        visible = bool(int(gt["Visibility"]))
        reported = bool(int(pred["Visibility"]))
        if not visible:
            kind = "fp2" if reported else "tn"
        elif not reported:
            kind = "fn"
        else:
            d = math.dist((float(gt["X"]), float(gt["Y"])), (float(pred["X"]) + dx, float(pred["Y"]) + dy))
            kind = "tp" if d < 4 else "fp1"
        counts[kind] += 1
    tp = counts["tp"]
    return {"counts": counts, "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def main():
    data = {clip: read_clip(clip) for clip in TRAIN + CHECK}
    grid = [(x / 2, y / 2) for x in range(-6, 7) for y in range(-6, 7)]
    chosen = min(grid, key=lambda xy: (-sum(score(data[clip], *xy)["f1"] for clip in TRAIN) / len(TRAIN), xy[0] ** 2 + xy[1] ** 2, xy))
    report = {"protocol": "Train: match2/3 equal-match mean F1 original <4px, [-3,3]x[-3,3] step .5; tie shortest then lexical. Freeze to train match4 and five public val matches. Compare official zero and fixed half-heatmap-pixel (1.875,1.875). Matches are units; model itself trained on train split.", "selected_offset": chosen, "clips": {}}
    for clip, rows in data.items():
        report["clips"][clip] = {"labels": len(rows), "official": score(rows, 0, 0), "fixed_half_pixel": score(rows, 1.875, 1.875), "train_offset": score(rows, *chosen)}
        print(clip, *(round(report["clips"][clip][k]["f1"] * 100, 3) for k in ("official", "fixed_half_pixel", "train_offset")))
    print("selected", chosen)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
