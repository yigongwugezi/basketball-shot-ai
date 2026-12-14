"""Audit exact temporal alignment of public dense proxy against sparse human points."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/racketvision_traj_audit/raw_protocol")
OUT = Path(__file__).with_name("racketvision_full_test_proxy_shift_2026-09-24.json")


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    assert split in {"test", "val", "train"}
    info = json.loads((ROOT / "annotations/dataset_info.json").read_text(encoding="utf-8"))
    selected = set(map(int, info["splits"][split]))
    clips = []
    for clip in info["clips"]:
        uid = int(clip["clip_uid"])
        if uid not in selected:
            continue
        sport, match, rally = clip["sport"], clip["match_id"], clip["round_id"]
        with (ROOT / sport / "interp_ball" / match / rally / "results.csv").open(newline="") as stream:
            proxy = {int(row["Frame"]): row for row in csv.DictReader(stream)}
        human = json.loads((ROOT / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
        errors = {shift: [] for shift in (-1, 0, 1)}
        visible = 0
        for index, row in human.items():
            visibility, x, y = row["ball"]
            if not int(visibility):
                continue
            visible += 1
            frame = int(index)
            for shift in errors:
                point = proxy.get(frame + shift)
                if point and int(point["Visibility"]):
                    errors[shift].append((frame, math.dist((x, y),
                                                             (float(point["X"]), float(point["Y"])))))
        paired = set(f for f, _ in errors[0]) & set(f for f, _ in errors[1])
        threeway = paired & set(f for f, _ in errors[-1])
        record = {"sport": sport, "match": match, "rally": rally, "uid": uid,
                  "human_visible": visible, "paired": len(paired), "threeway": len(threeway),
                  "scores": {str(shift): {"hits_10px": sum(f in paired and e <= 10 for f, e in values),
                                          "mean_error_px": (sum(e for f, e in values if f in paired) / len(paired)
                                                            if paired else None),
                                          "threeway_hits_10px": sum(f in threeway and e <= 10 for f, e in values)}
                             for shift, values in errors.items()}}
        clips.append(record)
    by_match = defaultdict(list)
    for clip in clips:
        by_match[(clip["sport"], clip["match"])].append(clip)
    matches = []
    for (sport, match), group in sorted(by_match.items()):
        paired = sum(c["paired"] for c in group)
        threeway = sum(c["threeway"] for c in group)
        matches.append({"sport": sport, "match": match, "clips": len(group), "paired": paired,
                        "threeway": threeway,
                        "score": {str(shift): {"hits_10px": sum(c["scores"][str(shift)]["hits_10px"] for c in group),
                                               "rate": (sum(c["scores"][str(shift)]["hits_10px"] for c in group) / paired
                                                        if paired else None),
                                               "mean_error_px": (sum(c["scores"][str(shift)]["mean_error_px"] * c["paired"]
                                                                     for c in group if c["paired"]) / paired
                                                                 if paired else None),
                                               "threeway_hits_10px": sum(c["scores"][str(shift)]["threeway_hits_10px"] for c in group)}
                                  for shift in (-1, 0, 1)}})
    summary = {}
    for sport in ("badminton", "tabletennis", "tennis"):
        group = [m for m in matches if m["sport"] == sport and m["paired"]]
        summary[sport] = {"clips": sum(m["clips"] for m in group), "matches": len(group),
                          "paired_rows": sum(m["paired"] for m in group),
                          "plus1_better_matches": sum(m["score"]["1"]["rate"] > m["score"]["0"]["rate"] for m in group),
                          "plus1_tied_matches": sum(m["score"]["1"]["rate"] == m["score"]["0"]["rate"] for m in group),
                          "match_macro_hit_rate": {str(shift): sum(m["score"][str(shift)]["rate"] for m in group) / len(group)
                                                   for shift in (0, 1)},
                          "match_macro_mean_error_px": {str(shift): sum(m["score"][str(shift)]["mean_error_px"]
                                                                      for m in group) / len(group)
                                                        for shift in (0, 1)},
                          "pooled_hits": {str(shift): sum(m["score"][str(shift)]["hits_10px"] for m in group)
                                          for shift in (0, 1)}}
    assert {c["uid"] for c in clips} == selected
    result = {"protocol": {"test": "racketvision_full_test_proxy_shift_freeze_2026-09-24.json",
                           "val": "RACKETVISION_VAL_SHIFT_CONFIRMATION_2026-09-28.md",
                           "train": "RACKETVISION_TRAIN_SHIFT_AUDIT_2026-09-28.md"}[split],
              "clips": clips, "matches": matches, "by_sport": summary}
    destination = {"test": OUT,
                   "val": OUT.with_name("racketvision_full_val_proxy_shift_2026-09-28.json"),
                   "train": OUT.with_name("racketvision_full_train_proxy_shift_2026-09-28.json")}[split]
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
