"""Test whether trivial sparse-anchor lag scanning already saturates two public sources."""

import csv
import io
import json
import math
import random
import zipfile
from collections import defaultdict
from pathlib import Path


RV = Path(r"local/data/public_data/downloads/racketvision_traj_audit/raw_protocol")
V3 = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OUT = Path(__file__).with_name("racketvision_sparse_lag_baseline_2026-09-27.json")
SHIFTS = (-1, 0, 1)
FIRST_FOUR = {("match_china2", "singles0"), ("match_yewtee", "singles0"),
              ("match_china", "doubles0"), ("match_clementi", "doubles0")}


def point(row):
    return ((float(row["X"]), float(row["Y"])) if int(row["Visibility"]) else None)


def anchors():
    groups = defaultdict(list)
    info = json.loads((RV / "annotations/dataset_info.json").read_text(encoding="utf-8"))
    test = set(map(int, info["splits"]["test"]))
    for clip in info["clips"]:
        uid = int(clip["clip_uid"])
        if uid not in test:
            continue
        sport, match, rally = clip["sport"], clip["match_id"], clip["round_id"]
        with (RV / sport / "interp_ball" / match / rally / "results.csv").open(newline="") as f:
            pred = {int(r["Frame"]): r for r in csv.DictReader(f)}
        human = json.loads((RV / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
        for frame, row in human.items():
            t = int(frame)
            if not int(row["ball"][0]) or not all(t+s in pred for s in SHIFTS):
                continue
            x, y = row["ball"][1:]
            hits = tuple(int((xy := point(pred[t+s])) is not None and math.dist((x, y), xy) <= 10)
                         for s in SHIFTS)
            groups[("RacketVision", sport, match)].append((uid, t, hits))
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(V3 / f"{domain}.zip") as archive:
            names = set(archive.namelist())
            for path in sorted(n for n in names if "/player_hit/" in n and n.endswith(".csv")):
                prefix, name = path.split("/player_hit/")
                match = prefix.split("/")[1]
                stem = name.removesuffix(".mp4_player_hit.csv")
                hit = list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))
                if not any(int(r["player_hit"]) > 0 for r in hit):
                    continue
                gt = list(csv.DictReader(io.StringIO(archive.read(
                    f"{prefix}/ball_trajectory/{stem}_ball.csv").decode("utf-8-sig"))))
                outpath = ((V3 / "tracknetv3_raw_eval" / match / f"{stem}_ball.csv")
                           if (match, stem) in FIRST_FOUR else
                           (V3 / "tracknetv3_eval" / match / f"{stem}_raw_ball.csv"))
                with outpath.open(newline="", encoding="utf-8-sig") as f:
                    pred = list(csv.DictReader(f))
                assert all(int(r["Frame"]) == i for i, r in enumerate(pred[:len(gt)]))
                for row in gt:
                    t = int(row["Frame"])
                    if not int(row["Visibility"]) or t < 1 or t+1 >= len(pred):
                        continue
                    xy = point(row)
                    hits = tuple(int((p := point(pred[t+s])) is not None and math.dist(xy, p) <= 10)
                                 for s in SHIFTS)
                    groups[("TrackNetV3", "badminton", match)].append((stem, t, hits))
    return groups


def spaced(items):
    kept, last = [], {}
    for clip, t, hits in sorted(items):
        if t - last.get(clip, -999) >= 8:
            kept.append((clip, t, hits))
            last[clip] = t
    return kept


def main():
    groups = anchors()
    result = {"protocol": "racketvision_sparse_lag_baseline_freeze_2026-09-27.json", "sources": {}}
    for source in ("RacketVision", "TrackNetV3"):
        matches = {"/".join(key[1:]): spaced(rows) for key, rows in groups.items() if key[0] == source}
        result["sources"][source] = {"matches": len(matches),
            "spaced_anchors": sum(len(v) for v in matches.values()), "budgets": {}}
        expected = 1 if source == "RacketVision" else 0
        for budget in (2, 4, 8):
            count = defaultdict(int)
            per_match = {}
            for match, rows in sorted(matches.items()):
                if len(rows) < budget+1:
                    continue
                subtotal = defaultdict(int)
                for repeat in range(100):
                    rng = random.Random(f"20260927|{source}|{match}|{budget}|{repeat}")
                    selected = set(rng.sample(range(len(rows)), budget))
                    scores = [sum(rows[i][2][j] for i in selected) for j in range(3)]
                    best = max(scores)
                    winner = [j for j, score in enumerate(scores) if score == best]
                    if len(winner) != 1:
                        subtotal["abstain"] += 1
                        continue
                    shift = SHIFTS[winner[0]]
                    subtotal["right" if shift == expected else "wrong"] += 1
                    if shift != 0:
                        held = [rows[i][2] for i in range(len(rows)) if i not in selected]
                        subtotal["heldout_delta_hit_sum"] += sum(h[winner[0]] - h[1] for h in held) / len(held)
                per_match[match] = dict(subtotal)
                for name in ("right", "wrong", "abstain"):
                    count[name] += subtotal[name]
            result["sources"][source]["budgets"][str(budget)] = {
                "eligible_matches": len(per_match), "right": count["right"],
                "wrong": count["wrong"], "abstain": count["abstain"], "per_match": per_match}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({s: {k: {n: v[n] for n in ("eligible_matches", "right", "wrong", "abstain")}
                           for k, v in d["budgets"].items()} for s, d in result["sources"].items()}, indent=2))


if __name__ == "__main__":
    main()
