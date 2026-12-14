"""Parameter-free nearest-player pseudo-label identity baseline at shot release."""

import gzip
import json
import math
import statistics
from pathlib import Path


ROOT = Path(r"local/data/public_data")
GAME_IDS = (114086, 114099, 114169, 114234, 114243,
            178442, 179612, 184439, 188630, 191313)
OUT = Path(__file__).with_name("skillcorner_shooter_nearest_score_2026-09-21.json")
RADII = (2, 4, 6)


def metrics(rows):
    total = len(rows)
    detected = [r for r in rows if r["prediction"] is not None]
    correct = sum(r["correct"] for r in rows)
    result = {"shots": total, "shooter_present": sum(r["shooter_present"] for r in rows),
              "predictions": len(detected), "correct_top1": correct,
              "accuracy_all_shots": correct / total if total else None,
              "correct_top3": sum(r["shooter_rank"] is not None and r["shooter_rank"] <= 3 for r in rows)}
    result["radii_ft"] = {}
    for radius in RADII:
        accepted = [r for r in detected if r["nearest_distance_ft"] <= radius]
        hits = sum(r["correct"] for r in accepted)
        result["radii_ft"][str(radius)] = {
            "accepted": len(accepted), "correct": hits,
            "precision_when_accepted": hits / len(accepted) if accepted else None,
            "accuracy_all_shots": hits / total if total else None}
    return result


def main():
    rows = []
    for game_id in GAME_IDS:
        source = ROOT / f"skillcorner_4bbed2e_{game_id}"
        shots = json.loads((source / f"{game_id}_dynamic_events.json").read_text())["shots"]
        targets = {shot["startFrame"] for shot in shots}
        frames = {}
        with gzip.open(source / f"{game_id}_tracking_data.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                frame = json.loads(line)
                if frame["frameIdx"] in targets:
                    frames[frame["frameIdx"]] = frame
        for shot in shots:
            frame = frames.get(shot["startFrame"])
            players = (frame["homePlayers"] + frame["awayPlayers"]) if frame else []
            ball = frame["ball"] if frame else {}
            shooter_present = any(player.get("playerId") == shot["shooterId"] for player in players)
            ranked = sorted(((math.dist(player["xyz"][:2], ball["xyz"][:2]), player["playerId"])
                             for player in players), key=lambda item: (item[0], item[1])) if ball else []
            prediction = ranked[0][1] if ranked else None
            shooter_rank = next((i for i, (_, player_id) in enumerate(ranked, 1)
                                 if player_id == shot["shooterId"]), None)
            rows.append({"game_id": game_id, "shot_id": shot["id"],
                         "shot_type": shot["shotType"] or "unknown",
                         "frame": shot["startFrame"], "shooter_id": shot["shooterId"],
                         "shooter_present": shooter_present, "player_count": len(players),
                         "prediction": prediction,
                         "nearest_distance_ft": ranked[0][0] if ranked else None,
                         "shooter_rank": shooter_rank,
                         "correct": prediction == shot["shooterId"]})
    per_game = {str(game_id): metrics([r for r in rows if r["game_id"] == game_id])
                for game_id in GAME_IDS}
    by_type = {kind: metrics([r for r in rows if r["shot_type"] == kind])
               for kind in sorted({r["shot_type"] for r in rows})}
    result = {"source_commit": "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66",
              "protocol": {"input": "same-source ball and player xyz at shot.startFrame",
                           "candidate_players": "all homePlayers and awayPlayers",
                           "ranking": "horizontal court distance, then playerId",
                           "radii_ft": RADII, "no_fitting": True,
                           "truth_status": "publisher-derived pseudo labels, not independent GT"},
              "overall": metrics(rows), "game_macro_accuracy": statistics.mean(
                  item["accuracy_all_shots"] for item in per_game.values()),
              "per_game": per_game, "by_shot_type": by_type, "predictions": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": result["overall"], "game_macro_accuracy": result["game_macro_accuracy"],
                      "per_game": {k: v["accuracy_all_shots"] for k, v in per_game.items()},
                      "by_shot_type": {k: v["accuracy_all_shots"] for k, v in by_type.items()}}, indent=2))


if __name__ == "__main__":
    main()
