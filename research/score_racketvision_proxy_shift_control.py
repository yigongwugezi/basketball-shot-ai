"""Check whether author-released dense proxy points lag sparse human video labels."""

import argparse
import csv
import json
import math
from pathlib import Path

from score_racketvision_time_proxy_selection import HERE, PROXY, load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    human = ({"/".join((video["sport"], video["match"], video["rally"])):
              {int(row["frame"]): row for row in video["predictions"]}
              for video in json.loads(args.aligned.read_text(encoding="utf-8"))}
             if args.aligned else load("aligned"))
    videos = []
    for key in sorted(human):
        sport, match, rally = key.split("/")
        path = PROXY / sport / "interp_ball" / match / rally / "results.csv"
        proxy = {int(row["Frame"]): row for row in csv.DictReader(path.open(newline="", encoding="utf-8"))}
        scores = {shift: {"hits_10px": 0, "error_sum_px": 0.0} for shift in (-1, 0, 1)}
        common = 0
        for frame, row in human[key].items():
            if not int(row["gt_visibility"]):
                continue
            candidate = {shift: proxy.get(frame + shift) for shift in scores}
            if any(point is None or not int(point["Visibility"]) for point in candidate.values()):
                continue
            common += 1
            for shift, point in candidate.items():
                error = math.dist((float(point["X"]), float(point["Y"])),
                                  (float(row["gt_x"]), float(row["gt_y"])))
                scores[shift]["hits_10px"] += error <= 10
                scores[shift]["error_sum_px"] += error
        assert common > 0
        videos.append({"video": key, "common_visible": common,
                       "shifts": {str(shift): {"hits_10px": score["hits_10px"],
                                               "hit_rate": score["hits_10px"] / common,
                                               "mean_error_px": score["error_sum_px"] / common}
                                  for shift, score in scores.items()}})
    macro = {str(shift): {metric: sum(v["shifts"][str(shift)][metric] for v in videos) / len(videos)
                          for metric in ("hit_rate", "mean_error_px")}
             for shift in (-1, 0, 1)}
    result = {"protocol": "racketvision_proxy_shift_control_freeze_2026-09-24.json",
              "videos": videos, "video_macro": macro,
              "positive_direction_videos": sum(v["shifts"]["1"]["hit_rate"] > v["shifts"]["0"]["hit_rate"]
                                               for v in videos)}
    out = args.output or HERE / "racketvision_proxy_shift_control_2026-09-24.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"video_macro": macro, "positive_direction_videos": result["positive_direction_videos"]}, indent=2))


if __name__ == "__main__":
    main()
