"""Compare two frozen BallTrack time windows against public human and proxy points."""

import argparse
import csv
import json
import math
from pathlib import Path


HERE = Path(__file__).parent
PROXY = Path(r"local/data/public_data/downloads/racketvision_traj_audit/raw_protocol")
FILES = {
    "aligned": [
        "racketvision_balltrack_official_val_probe_2026-09-21.json",
        "racketvision_balltrack_official_val_expansion_2026-09-21.json",
        "racketvision_tabletennis_index_aligned_2026-09-23.json",
    ],
    "cli": [
        "racketvision_balltrack_official_val_cli_index_2026-09-21.json",
        "racketvision_balltrack_official_val_expansion_cli_index_2026-09-21.json",
        "racketvision_tabletennis_index_cli_2026-09-23.json",
    ],
}


def load(name):
    rows = {}
    for filename in FILES[name]:
        for video in json.loads((HERE / filename).read_text(encoding="utf-8")):
            key = "/".join((video["sport"], video["match"], video["rally"]))
            assert key not in rows
            rows[key] = {int(row["frame"]): row for row in video["predictions"]}
    return rows


def distance(point, target):
    if point[0] is None or point[1] is None:
        return None
    return math.dist(point, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.aligned or args.cli:
        assert args.aligned and args.cli and args.output
        def from_file(path):
            return {"/".join((video["sport"], video["match"], video["rally"])):
                    {int(row["frame"]): row for row in video["predictions"]}
                    for video in json.loads(path.read_text(encoding="utf-8"))}
        aligned, cli = from_file(args.aligned), from_file(args.cli)
    else:
        aligned, cli = load("aligned"), load("cli")
    assert aligned.keys() == cli.keys() and len(aligned) in (6, 9)
    videos = []
    for key in sorted(aligned):
        sport, match, rally = key.split("/")
        path = PROXY / sport / "interp_ball" / match / rally / "results.csv"
        proxy = {int(row["Frame"]): row for row in csv.DictReader(path.open(newline="", encoding="utf-8"))}
        assert aligned[key].keys() == cli[key].keys()
        stats = {name: {source: {"hits_10px": 0, "detected": 0, "detected_error_sum_px": 0.0}
                        for source in ("human", "proxy")} for name in ("aligned", "cli")}
        included = 0
        proxy_human_hits = 0
        proxy_human_error = 0.0
        human_visible = sum(int(row["gt_visibility"]) == 1 for row in aligned[key].values())
        for frame, human in aligned[key].items():
            pseudo = proxy[frame]
            if not int(human["gt_visibility"]) or not int(pseudo["Visibility"]):
                continue
            included += 1
            targets = {"human": (float(human["gt_x"]), float(human["gt_y"])),
                       "proxy": (float(pseudo["X"]), float(pseudo["Y"]))}
            proxy_error = math.dist(targets["human"], targets["proxy"])
            proxy_human_error += proxy_error
            proxy_human_hits += proxy_error <= 10
            for name, data in (("aligned", aligned), ("cli", cli)):
                row = data[key][frame]
                assert (row["gt_visibility"], row["gt_x"], row["gt_y"]) == (
                    human["gt_visibility"], human["gt_x"], human["gt_y"])
                for source, target in targets.items():
                    error = distance((row["pred_x"], row["pred_y"]), target)
                    if error is not None:
                        stats[name][source]["detected"] += 1
                        stats[name][source]["detected_error_sum_px"] += error
                        stats[name][source]["hits_10px"] += error <= 10
        assert included > 0
        for method in stats.values():
            for score in method.values():
                score["hit_rate"] = score["hits_10px"] / included
                score["detected_mean_error_px"] = (score.pop("detected_error_sum_px") / score["detected"]
                                                     if score["detected"] else None)
        videos.append({"video": key, "human_visible": human_visible, "common_visible": included,
                       "proxy_human_hits_10px": proxy_human_hits,
                       "proxy_human_mean_error_px": proxy_human_error / included, "methods": stats})
    macro = {source: {name: sum(v["methods"][name][source]["hit_rate"] for v in videos) / len(videos)
                      for name in ("aligned", "cli")} for source in ("human", "proxy")}
    result = {"protocol": ("racketvision_fresh_six_selection_freeze_2026-09-24.json"
                           if args.aligned else "racketvision_time_proxy_selection_freeze_2026-09-24.json"),
              "videos": videos, "video_macro_hit_rate": macro,
              "selected_by_human": max(macro["human"], key=macro["human"].get),
              "selected_by_proxy": max(macro["proxy"], key=macro["proxy"].get)}
    out = args.output or HERE / "racketvision_time_proxy_selection_2026-09-24.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("video_macro_hit_rate", "selected_by_human", "selected_by_proxy")}, indent=2))


if __name__ == "__main__":
    main()
