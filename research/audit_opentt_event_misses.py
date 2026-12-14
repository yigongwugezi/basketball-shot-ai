"""Post-hoc, non-scoring diagnosis of misses from the frozen OpenTT event baseline."""

import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).parent
REPO = Path(r"local/data/public_data/downloads/extended_openttgames_repo")
PREFIXES = ("left_forehand_", "left_backhand_", "right_forehand_", "right_backhand_")


def inspect(source):
    upper = source.replace("_", "").upper()
    events = json.loads((REPO / "data/raw/game_data/test" / f"{source}.json").read_text())
    ball_labels = json.loads((REPO / "data/raw/ball_data/test" / f"{source}.json").read_text())
    track = json.loads((HERE / f"EXTENDED_OPENTTGAMES_BALLTRACK_{upper}_DENSE_2026-09-21.json").read_text())["predictions"]
    trace = json.loads((HERE / f"EXTENDED_OPENTTGAMES_{upper}_EVENT_TRACE_2026-09-21.json").read_text())
    selected = {row["frame"] for row in trace["selected"]}
    candidates = {row["frame"] for row in trace["candidates"]}
    rows = []
    for key, label in events.items():
        if not label.startswith(PREFIXES):
            continue
        frame = int(key)
        has_published_ball = any(
            (point := ball_labels.get(str(index))) is not None and point["x"] >= 0 and point["y"] >= 0
            for index in range(frame - 5, frame + 6))
        if any(abs(index - frame) <= 3 for index in selected):
            category = "matched"
        elif any(abs(index - frame) <= 3 for index in candidates):
            category = "candidate_suppressed_by_nms"
        else:
            triples = [(track[index - 4]["x"], track[index]["x"], track[index + 4]["x"])
                       for index in range(max(4, frame - 3), min(len(track) - 4, frame + 4))]
            valid = [triple for triple in triples if all(x is not None for x in triple)]
            in_zone = [triple for triple in valid if triple[1] <= 650 or triple[1] >= 1260]
            reversal = [triple for triple in in_zone if (triple[1] - triple[0]) * (triple[2] - triple[1]) < 0]
            if not valid:
                category = "no_complete_nine_frame_track_triplet"
            elif not in_zone:
                category = "track_outside_fixed_strike_zone"
            elif not reversal:
                category = "no_x_reversal"
            else:
                category = "reversal_below_16px_displacement"
        rows.append({"frame": frame, "category": category, "published_valid_ball_within_5f": has_published_ball})
    counts = Counter(row["category"] for row in rows)
    coverage = Counter((row["category"] == "matched", row["published_valid_ball_within_5f"]) for row in rows)
    return {"truth": len(rows), "categories": dict(counts),
            "match_by_published_ball_coverage": {f"matched={match},ball_gt={ball}": number
                                                 for (match, ball), number in sorted(coverage.items())},
            "rows": sorted(rows, key=lambda row: row["frame"])}


def main():
    sources = [f"test_{index}" for index in range(1, 8)
               if (HERE / f"EXTENDED_OPENTTGAMES_TEST{index}_EVENT_TRACE_2026-09-21.json").exists()]
    result = {"sources": sources, "protocol": "post-hoc categories only; no score or model selection changes",
              "per_source": {source: inspect(source) for source in sources}}
    total = Counter()
    for row in result["per_source"].values():
        total.update(row["categories"])
    result["aggregate_categories"] = dict(total)
    output = HERE / "EXTENDED_OPENTTGAMES_EVENT_MISS_AUDIT_2026-09-21.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["aggregate_categories"])


if __name__ == "__main__":
    main()
