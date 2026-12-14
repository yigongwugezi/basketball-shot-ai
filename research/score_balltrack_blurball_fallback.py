"""Score a fixed, GT-free BallTrack-then-BlurBall fallback on public clips."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_balltrack_direct_threshold import score


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
SOURCE = ROOT / "balltrack_blurball_train_oracle.json"
OUTPUT = ROOT / "balltrack_blurball_train_fallback.json"


def main():
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    result = {"rule": "BallTrack point if present, otherwise BlurBall point", "clips": {}}
    pooled = []
    for name, clip in data["clips"].items():
        rows = []
        for item in clip["details"]:
            row = {"Visibility": int(item["gt_visible"]), "X": item["gt"][0], "Y": item["gt"][1]}
            point = item["balltrack"] if item["balltrack"] is not None else item["blurball"]
            rows.append((row, point))
        result["clips"][name] = score(rows)
        pooled.extend(rows)
    result["pooled"] = score(pooled)
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
