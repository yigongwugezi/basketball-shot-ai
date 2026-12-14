"""Check physical-frame alignment of a second public ball-tracking pipeline."""

import csv
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OUT = Path(__file__).with_name("tracknetv3_temporal_control_2026-09-27.json")
SHIFTS = (-2, -1, 0, 1, 2)
FIRST_FOUR = {("match_china2", "singles0"), ("match_yewtee", "singles0"),
              ("match_china", "doubles0"), ("match_clementi", "doubles0")}


def rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def run():
    matches = defaultdict(lambda: {"frames": 0, "hits": Counter(), "reports": Counter(), "clips": 0})
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
            names = set(archive.namelist())
            for hit_path in sorted(n for n in names if "/player_hit/" in n and n.endswith(".csv")):
                prefix, filename = hit_path.split("/player_hit/")
                match = prefix.split("/")[1]
                stem = filename.removesuffix(".mp4_player_hit.csv")
                if not any(int(r["player_hit"]) > 0 for r in rows(archive, hit_path)):
                    continue
                truth = rows(archive, f"{prefix}/ball_trajectory/{stem}_ball.csv")
                path = ((ROOT / "tracknetv3_raw_eval" / match / f"{stem}_ball.csv")
                        if (match, stem) in FIRST_FOUR else
                        (ROOT / "tracknetv3_eval" / match / f"{stem}_raw_ball.csv"))
                pred = list(csv.DictReader(path.open(newline="", encoding="utf-8-sig")))
                assert all(int(r["Frame"]) == i for i, r in enumerate(pred[:len(truth)])), path
                item = matches[match]
                item["clips"] += 1
                for target in truth:
                    t = int(target["Frame"])
                    if target["Visibility"] != "1" or t < 2 or t + 2 >= len(pred):
                        continue
                    item["frames"] += 1
                    x, y = float(target["X"]), float(target["Y"])
                    for shift in SHIFTS:
                        row = pred[t + shift]
                        if row["Visibility"] != "1":
                            continue
                        item["reports"][shift] += 1
                        item["hits"][shift] += math.hypot(float(row["X"]) - x,
                                                          float(row["Y"]) - y) <= 10
    assert len(matches) == 4 and sum(v["clips"] for v in matches.values()) == 18
    result = {"protocol": "tracknetv3_temporal_control_freeze_2026-09-27.json", "matches": {}, "macro": {}}
    for match, item in sorted(matches.items()):
        assert item["frames"] > 0
        result["matches"][match] = {"clips": item["clips"], "human_visible_frames": item["frames"],
            "hits10": {str(s): item["hits"][s] for s in SHIFTS},
            "reported": {str(s): item["reports"][s] for s in SHIFTS},
            "hit_rate": {str(s): item["hits"][s] / item["frames"] for s in SHIFTS}}
    result["macro"] = {str(s): sum(v["hit_rate"][str(s)] for v in result["matches"].values()) / 4
                       for s in SHIFTS}
    result["best_shift_by_match"] = {m: max(SHIFTS, key=lambda s: (v["hit_rate"][str(s)], -abs(s)))
                                     for m, v in result["matches"].items()}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"macro": result["macro"], "best_shift_by_match": result["best_shift_by_match"]}, indent=2))


if __name__ == "__main__":
    run()
