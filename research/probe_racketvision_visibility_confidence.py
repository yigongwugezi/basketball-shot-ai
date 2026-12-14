"""Frozen confidence-only visibility diagnostic on public RacketVision labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def macro(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row["match"]].append(row)
    recall, fpr = [], []
    for match_rows in groups.values():
        pos = [r for r in match_rows if r["human_visible"]]
        neg = [r for r in match_rows if not r["human_visible"]]
        if pos:
            recall.append(float(np.mean([r[field] for r in pos])))
        if neg:
            fpr.append(float(np.mean([r[field] for r in neg])))
    return {"matches": len(groups), "matches_with_human_visible": len(recall), "matches_with_human_invisible": len(fpr),
            "match_macro_recall": float(np.mean(recall)) if recall else None,
            "match_macro_false_visible_rate": float(np.mean(fpr)) if fpr else None,
            "visible_rows": sum(r["human_visible"] for r in rows),
            "invisible_rows": sum(not r["human_visible"] for r in rows),
            "true_visible_claims": sum(r["human_visible"] and r[field] for r in rows),
            "false_visible_claims": sum(not r["human_visible"] and r[field] for r in rows)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    info = json.loads((a.root / "annotations/dataset_info.json").read_text())
    splits = {int(uid): name for name, ids in info["splits"].items() for uid in ids}
    data = defaultdict(lambda: defaultdict(list))
    for clip in info["clips"]:
        uid = int(clip["clip_uid"])
        split = splits[uid]
        if split not in ("train", "test"):
            continue
        sport, match, rnd = clip["sport"], clip["match_id"], clip["round_id"]
        labels = json.loads((a.root / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
        track = pd.read_csv(a.root / sport / "interp_ball" / match / rnd / "results.csv").set_index("Frame")
        for fs, item in labels.items():
            frame = int(fs)+1
            if frame not in track.index:
                continue
            row = track.loc[frame]
            raw = bool(int(row.Visibility)>0 and (float(row.X)!=0 or float(row.Y)!=0))
            data[sport][split].append({"match": match, "human_visible": bool(item["ball"][0]),
                                       "raw": raw, "confidence": float(row.Confidence)})
    out = {"protocol": "racketvision_visibility_confidence_freeze_2026-09-24.json", "sports": {}}
    for sport, splits in sorted(data.items()):
        train, test = splits["train"], splits["test"]
        positives = [r["confidence"] for r in train if r["human_visible"] and r["raw"]]
        threshold = float(np.quantile(positives, 0.05))
        for row in train + test:
            row["confidence_filter"] = row["raw"] and row["confidence"] >= threshold
        eligible = [r for r in test if r["raw"]]
        labels = [r["human_visible"] for r in eligible]
        auc = float(roc_auc_score(labels, [r["confidence"] for r in eligible])) if len(set(labels)) == 2 else None
        out["sports"][sport] = {"train_threshold_5th_percentile": threshold,
                                 "train_raw": macro(train, "raw"),
                                 "train_confidence_filter": macro(train, "confidence_filter"),
                                 "test_raw": macro(test, "raw"),
                                 "test_confidence_filter": macro(test, "confidence_filter"),
                                 "test_auc_conditional_on_raw_proxy_point": auc}
    a.output.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
