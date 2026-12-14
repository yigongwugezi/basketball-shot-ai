"""Leave-one-game-out ridge candidate ranker for source-derived shooter IDs."""

import gzip
import json
import math
import statistics
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data")
GAME_IDS = (114086, 114099, 114169, 114234, 114243,
            178442, 179612, 184439, 188630, 191313)
OUT = Path(__file__).with_name("skillcorner_temporal_identity_heldout_score_2026-09-21.json")


def horizontal_distance(frame, player_id):
    if frame is None or not frame["ball"]:
        return None
    player = next((p for p in frame["homePlayers"] + frame["awayPlayers"]
                   if p.get("playerId") == player_id), None)
    if player is None:
        return None
    return math.dist(frame["ball"]["xyz"][:2], player["xyz"][:2])


def load_shots():
    shots_all = []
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
            frame = shot["startFrame"]
            current = frames.get(frame)
            people = (current["homePlayers"] + current["awayPlayers"]) if current else []
            candidates = []
            for person in people if current and current["ball"] else []:
                player_id = person["playerId"]
                d0 = horizontal_distance(current, player_id)
                before = horizontal_distance(frames.get(frame - 5), player_id)
                after = horizontal_distance(frames.get(frame + 5), player_id)
                d_before = d0 if before is None else before
                d_after = d0 if after is None else after
                features = [d_before, d0, d_after, d_after - d_before,
                            min(d_before, d0, d_after), person["speed"],
                            float(bool(person["isDetected"])),
                            float(before is None), float(after is None)]
                candidates.append({"player_id": player_id, "d0": d0, "features": features})
            static = min(candidates, key=lambda item: (item["d0"], item["player_id"]))["player_id"] if candidates else None
            shots_all.append({"game_id": game_id, "shot_id": shot["id"],
                              "shot_type": shot["shotType"] or "unknown",
                              "shooter_id": shot["shooterId"], "static_prediction": static,
                              "candidates": candidates})
    return shots_all


def train_ranker(shots, heldout):
    candidates = [(candidate, shot["shooter_id"])
                  for shot in shots if shot["game_id"] != heldout
                  for candidate in shot["candidates"]]
    x = np.asarray([candidate["features"] for candidate, _ in candidates], dtype=np.float64)
    y = np.asarray([candidate["player_id"] == truth for candidate, truth in candidates], dtype=np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1
    scaled = (x - mean) / std
    design = np.column_stack([np.ones(len(x)), scaled])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, std, coefficients


def score(shots):
    total = len(shots)
    return {"shots": total,
            "static_correct": sum(s["static_prediction"] == s["shooter_id"] for s in shots),
            "temporal_correct": sum(s["temporal_prediction"] == s["shooter_id"] for s in shots),
            "temporal_top3_correct": sum(s["shooter_id"] in s["temporal_top3"] for s in shots),
            "temporal_accuracy": sum(s["temporal_prediction"] == s["shooter_id"] for s in shots) / total if total else None,
            "static_wrong_temporal_right": sum(s["static_prediction"] != s["shooter_id"] and
                                               s["temporal_prediction"] == s["shooter_id"] for s in shots),
            "static_right_temporal_wrong": sum(s["static_prediction"] == s["shooter_id"] and
                                               s["temporal_prediction"] != s["shooter_id"] for s in shots)}


def main():
    shots = load_shots()
    if len(shots) != 1459:
        raise ValueError("shot denominator changed")
    for heldout in GAME_IDS:
        mean, std, coefficients = train_ranker(shots, heldout)
        for shot in shots:
            if shot["game_id"] != heldout:
                continue
            for candidate in shot["candidates"]:
                features = (np.asarray(candidate["features"]) - mean) / std
                candidate["score"] = float(coefficients[0] + features @ coefficients[1:])
            ranked = sorted(shot["candidates"], key=lambda item: (-item["score"], item["player_id"]))
            shot["temporal_prediction"] = ranked[0]["player_id"] if ranked else None
            shot["temporal_top3"] = [c["player_id"] for c in ranked[:3]]
    per_game = {str(game_id): score([s for s in shots if s["game_id"] == game_id])
                for game_id in GAME_IDS}
    by_type = {kind: score([s for s in shots if s["shot_type"] == kind])
               for kind in sorted({s["shot_type"] for s in shots})}
    result = {"source_commit": "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66",
              "protocol": {"unit": "shot", "holdout": "one whole game per fold",
                           "features": ["d_before5", "d0", "d_after5", "after_minus_before",
                                        "min_three", "player_speed0", "player_detected0",
                                        "before_missing", "after_missing"],
                           "fit": "training-game standardized ridge least squares, L2=1, intercept unpenalized",
                           "candidate_set": "all players at release", "truth": "source-derived pseudo label"},
              "overall": score(shots),
              "game_macro_temporal_accuracy": statistics.mean(row["temporal_accuracy"] for row in per_game.values()),
              "per_game": per_game, "by_shot_type": by_type,
              "predictions": [{k: v for k, v in shot.items() if k != "candidates"} for shot in shots]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": result["overall"],
                      "game_macro_temporal_accuracy": result["game_macro_temporal_accuracy"],
                      "per_game": per_game, "by_shot_type": by_type}, indent=2))


if __name__ == "__main__":
    main()
