"""Post-score diagnostics from the frozen Batch29 detector predictions."""

import json
import math
from pathlib import Path


HERE = Path(__file__).parent
SOURCE = HERE / "BATCH29_EXTERNAL_BALL_DETECTOR_SCORE_2026-09-21.json"
OUT = HERE / "BATCH29_EXTERNAL_BALL_DIAGNOSTICS_2026-09-21.json"
THRESHOLD = .15


def hits(row):
    if row["ball_visible"] is not True:
        return None
    boxes = [box for box in row["boxes"] if box["confidence"] >= THRESHOLD]
    good = lambda box: math.dist(row["gt_center_xy"], box["center"]) <= row["gt_apparent_diameter_px"]
    return {"candidate": bool(boxes), "top": bool(boxes and good(boxes[0])),
            "any": any(good(box) for box in boxes)}


def main():
    score = json.loads(SOURCE.read_text())
    result = {"diagnostic_after_primary_score": True, "threshold": THRESHOLD, "models": {}}
    top_by_model = {}
    for name, run in score["runs"].items():
        rows = run["predictions"]
        state = {row["annotation_id"]: hits(row) for row in rows if row["ball_visible"] is True}
        top_by_model[name] = {key for key, value in state.items() if value["top"]}
        offsets = {}
        for offset in (-2, 0, 2, 4, 6):
            selected = [row for row in rows if row["relative_to_release_frames"] == offset and
                        row["ball_visible"] is True]
            offsets[str(offset)] = {"visible": len(selected),
                                    "top1_1D": sum(state[row["annotation_id"]]["top"] for row in selected)}
        by_event = {(row["clip_id"], row["relative_to_release_frames"]): state[row["annotation_id"]]
                    for row in rows if row["ball_visible"] is True}
        events = {row["clip_id"] for row in rows}
        eligible = [event for event in events if (event, 0) in by_event and (event, 2) in by_event]
        values = list(state.values())
        result["models"][name] = {
            "failure_decomposition_visible": {
                "top_correct": sum(value["top"] for value in values),
                "true_candidate_not_selected": sum(value["any"] and not value["top"] for value in values),
                "wrong_candidates_only": sum(value["candidate"] and not value["any"] for value in values),
                "no_candidate": sum(not value["candidate"] for value in values),
            },
            "by_release_offset_frames": offsets,
            "release_and_plus2_visible_events": len(eligible),
            "release_and_plus2_both_top1_1D": sum(by_event[(event, 0)]["top"] and
                                                   by_event[(event, 2)]["top"] for event in eligible),
        }
    a, b = top_by_model["ebard_yolov8n"], top_by_model["deepsport_arena_yolo11n"]
    result["ebard_vs_deepsport_paired"] = {"both": len(a & b), "ebard_only": len(a-b),
                                           "deepsport_only": len(b-a), "neither": 99-len(a | b)}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
