"""Alternating-anchor audit of real temporal pseudo-label error in RacketVision."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def q(x):
    x = np.asarray(x, float)
    return {"count": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
            "p95": float(np.quantile(x, .95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    info = json.loads((a.root / "annotations/dataset_info.json").read_text())
    stats = defaultdict(lambda: defaultdict(list))
    for clip in info["clips"]:
        uid, sport, match, rnd = int(clip["clip_uid"]), clip["sport"], clip["match_id"], clip["round_id"]
        ann = json.loads((a.root / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
        track = pd.read_csv(a.root / sport / "interp_ball" / match / rnd / "results.csv")
        labels = [(int(f), *obj["ball"]) for f, obj in ann.items()]
        labels.sort()
        # Alternate annotated frames. Support/query roles reverse in fold 1.
        clip_raw, clip_corr = [], []
        for fold in (0, 1):
            support, query = labels[fold::2], labels[1-fold::2]
            sf, sr = [], []
            for f, vis, x, y in support:
                if int(vis) and f < len(track) and int(track.iloc[f].Visibility):
                    sf.append(f)
                    sr.append([float(x) - float(track.iloc[f].X), float(y) - float(track.iloc[f].Y)])
            if len(sf) < 2:
                continue
            sr = np.asarray(sr)
            for f, vis, x, y in query:
                if not int(vis) or f >= len(track) or not int(track.iloc[f].Visibility):
                    continue
                pred = track.iloc[f][["X", "Y"]].to_numpy(float)
                residual = np.array([np.interp(f, sf, sr[:, j]) for j in range(2)])
                raw = math.hypot(pred[0] - x, pred[1] - y)
                corr = math.hypot(pred[0] + residual[0] - x, pred[1] + residual[1] - y)
                stats[sport]["raw_errors"].append(raw)
                stats[sport]["corrected_errors"].append(corr)
                clip_raw.append(raw); clip_corr.append(corr)
        if clip_raw:
            stats[sport]["clip_raw_mean"].append(float(np.mean(clip_raw)))
            stats[sport]["clip_corrected_mean"].append(float(np.mean(clip_corr)))
    out = {}
    for sport, s in sorted(stats.items()):
        raw, corr = s["raw_errors"], s["corrected_errors"]
        out[sport] = {
            "raw": q(raw), "linear_residual_interpolation": q(corr),
            "micro_mean_improvement_fraction": 1 - np.mean(corr) / np.mean(raw),
            "clip_macro_raw_mean_px": float(np.mean(s["clip_raw_mean"])),
            "clip_macro_corrected_mean_px": float(np.mean(s["clip_corrected_mean"])),
            "clip_macro_improvement_fraction": 1 - np.mean(s["clip_corrected_mean"]) / np.mean(s["clip_raw_mean"]),
            "clips": len(s["clip_raw_mean"]),
        }
    result = {
        "protocol": "two-fold alternating sparse human anchors within each clip; fit residual interpolation on one half and score the other",
        "independence_warning": "frames are correlated; clip macro is the source-level summary",
        "sports": out,
    }
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
