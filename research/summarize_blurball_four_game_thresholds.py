"""Summarize frozen public BlurBall 0.5/0.3/blob-gate comparisons by game."""

import json
from collections import Counter
from pathlib import Path


root = Path(r"local/workspace/research_tmp")
methods = ("official_05", "direct_03", "hybrid_blob_frozen")
games = {}
for game in ("22", "23", "24", "25"):
    source = root / f"BLURBALL_GAME{game}" / f"game{game}_weak_candidate_audit.json"
    games[game] = json.loads(source.read_text())["overall"]


def f1(counts):
    tp = counts["tp"]
    precision = tp / (tp + counts["fp1"] + counts["fp2"])
    recall = tp / (tp + counts["fn"])
    return 2 * precision * recall / (precision + recall)


pooled = {}
for method in methods:
    counts = sum(
        (Counter({key: games[g][method].get(key, 0)
                  for key in ("tp", "tn", "fp1", "fp2", "fn")})
         for g in games),
        Counter(),
    )
    pooled[method] = {**counts, "f1": f1(counts)}
    assert sum(counts.values()) == 12696

result = {
    "protocol": "BlurBall public endpoint WASB best; original 4px, Step3; blob score >=2.3423688 selected on public badminton match7, frozen before BlurBall scoring; game is independent reporting unit; author's current code may select best checkpoint on test",
    "games": {game: {"frames": row["frames"],
                      "weak_categories": row["weak_categories"],
                      **{method: row[method] for method in methods}}
              for game, row in games.items()},
    "pooled": pooled,
    "game_equal_f1": {
        method: sum(games[g][method]["f1"] for g in games) / len(games)
        for method in methods
    },
}
output = Path(r"local/research/BLURBALL_AUDIT_20261004/four_game_threshold_comparison.json")
output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({"pooled": pooled, "game_equal_f1": result["game_equal_f1"]}, indent=2))
