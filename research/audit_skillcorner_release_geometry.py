"""Check plausibility of source-derived release events against source-derived tracks."""

import gzip
import json
import math
import statistics
from pathlib import Path


ROOT = Path(r"local/data/public_data")
GAME_IDS = (114086, 114099, 114169, 114234, 114243,
            178442, 179612, 184439, 188630, 191313)
OUT = Path(__file__).with_name("skillcorner_release_geometry_qc_2026-09-21.json")


def point_at(frame, shooter_id):
    if not frame or not frame["ball"]:
        return None
    person = next((p for p in frame["homePlayers"] + frame["awayPlayers"]
                   if p.get("playerId") == shooter_id), None)
    if person is None:
        return None
    ball = frame["ball"]
    return {"horizontal_distance_ft": math.dist(ball["xyz"][:2], person["xyz"][:2]),
            "ball_z_ft": ball["xyz"][2], "ball_speed_ft_s": ball["speed"]}


def percentiles(values):
    values = sorted(values)
    if not values:
        return None
    return {"median": statistics.median(values),
            "p90": values[round(.9 * (len(values) - 1))],
            "max": values[-1]}


def main():
    observations = []
    for game_id in GAME_IDS:
        source = ROOT / f"skillcorner_4bbed2e_{game_id}"
        shots = json.loads((source / f"{game_id}_dynamic_events.json").read_text())["shots"]
        targets = {shot["startFrame"] + offset for shot in shots for offset in (-5, 0, 5)}
        frames = {}
        with gzip.open(source / f"{game_id}_tracking_data.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                frame = json.loads(line)
                if frame["frameIdx"] in targets:
                    frames[frame["frameIdx"]] = frame
        for shot in shots:
            start = shot["startFrame"]
            obs = {"game_id": game_id, "shot_id": shot["id"], "shot_type": shot["shotType"],
                   "before_5": point_at(frames.get(start - 5), shot["shooterId"]),
                   "release": point_at(frames.get(start), shot["shooterId"]),
                   "after_5": point_at(frames.get(start + 5), shot["shooterId"])}
            observations.append(obs)
    available = [o for o in observations if o["release"]]
    paired = [o for o in available if o["before_5"] and o["after_5"]]
    summary = {
        "shots": len(observations), "release_ball_and_shooter_present": len(available),
        "both_flanks_present": len(paired),
        "release_horizontal_distance_ft": percentiles([o["release"]["horizontal_distance_ft"] for o in available]),
        "release_ball_z_ft": percentiles([o["release"]["ball_z_ft"] for o in available]),
        "release_horizontal_over_6ft": sum(o["release"]["horizontal_distance_ft"] > 6 for o in available),
        "release_horizontal_over_10ft": sum(o["release"]["horizontal_distance_ft"] > 10 for o in available),
        "after_further_than_before": sum(o["after_5"]["horizontal_distance_ft"] >
                                       o["before_5"]["horizontal_distance_ft"] for o in paired),
        "by_shot_type": {},
    }
    for kind in sorted({o["shot_type"] or "unknown" for o in observations}):
        group = [o for o in available if (o["shot_type"] or "unknown") == kind]
        summary["by_shot_type"][kind] = {
            "count": len(group),
            "horizontal_distance_ft": percentiles([o["release"]["horizontal_distance_ft"] for o in group]),
            "over_6ft": sum(o["release"]["horizontal_distance_ft"] > 6 for o in group),
        }
    result = {"source_commit": "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66",
              "lag_frames": 5, "fps": 25, "summary": summary,
              "interpretation": "Within-source geometry consistency, not independent ground truth.",
              "observations": observations}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
