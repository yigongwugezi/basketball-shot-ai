"""Recompute public sparse-human/proxy quality with the verified CSV shift."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    info = json.loads((a.root / "annotations/dataset_info.json").read_text())
    split = {int(uid): name for name, ids in info["splits"].items() for uid in ids}
    groups = defaultdict(lambda: {"clips": 0, "matches": defaultdict(lambda: {0: [], 1: []}),
                                  "visible": {0: [0, 0, 0, 0], 1: [0, 0, 0, 0]},
                                  "paired_errors": {0: [], 1: []}})
    skipped = 0
    for clip in info["clips"]:
        uid = int(clip["clip_uid"])
        sport, match, rnd = clip["sport"], clip["match_id"], clip["round_id"]
        d = groups[(sport, split[uid])]
        d["clips"] += 1
        ann = json.loads((a.root / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
        track = pd.read_csv(a.root / sport / "interp_ball" / match / rnd / "results.csv").set_index("Frame")
        for frame_s, row in ann.items():
            f = int(frame_s)
            if f not in track.index or f+1 not in track.index:
                skipped += 1
                continue
            hv, hx, hy = row["ball"]
            for shift in (0, 1):
                pred = track.loc[f+shift]
                pv = int(pred.Visibility) > 0 and (float(pred.X) != 0 or float(pred.Y) != 0)
                d["visible"][shift][2*int(bool(hv))+int(pv)] += 1
            if not hv:
                continue
            p0, p1 = track.loc[f], track.loc[f+1]
            if not (int(p0.Visibility) > 0 and int(p1.Visibility) > 0):
                continue
            if (float(p0.X) == 0 and float(p0.Y) == 0) or (float(p1.X) == 0 and float(p1.Y) == 0):
                continue
            for shift, pred in ((0, p0), (1, p1)):
                err = float(np.hypot(float(pred.X)-hx, float(pred.Y)-hy))
                d["paired_errors"][shift].append(err)
                d["matches"][match][shift].append(err)
    out = {"protocol": "racketvision_all_splits_shift_quality_freeze_2026-09-24.json", "skipped_edge_annotations": skipped, "groups": {}}
    for (sport, name), d in sorted(groups.items()):
        matches = d["matches"]
        out["groups"][f"{sport}/{name}"] = {
            "clips": d["clips"], "matches_with_paired_visible_rows": len(matches),
            "paired_visible_rows": len(d["paired_errors"][0]),
            "paired_row_mean_error_px": {str(s): float(np.mean(d["paired_errors"][s])) for s in (0, 1)},
            "paired_row_median_error_px": {str(s): float(np.median(d["paired_errors"][s])) for s in (0, 1)},
            "match_macro_mean_error_px": {str(s): float(np.mean([np.mean(v[s]) for v in matches.values()])) for s in (0, 1)},
            "matches_improved_by_shift": int(sum(np.mean(v[1]) < np.mean(v[0]) for v in matches.values())),
            "visibility_confusion_counts_human0_proxy0_human0_proxy1_human1_proxy0_human1_proxy1": {str(s): d["visible"][s] for s in (0, 1)}
        }
    a.output.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
