"""Aggregate all seven frozen OpenTT full-video source scores without tuning."""

import json
import statistics
from pathlib import Path


HERE = Path(__file__).parent


def main():
    source_rows = {}
    for index in range(1, 8):
        name = f"test_{index}"
        ball = json.loads((HERE / f"EXTENDED_OPENTTGAMES_BALLTRACK_TEST{index}_DENSE_SCORE_2026-09-21.json").read_text())
        source_rows[name] = {key: ball[key] for key in
                             ("visible", "detected_visible", "within_10px", "invisible",
                              "rejected_invisible", "mean_error_detected_px",
                              "median_error_detected_px", "max_error_detected_px")}
    event = json.loads((HERE / "EXTENDED_OPENTTGAMES_ALL_AVAILABLE_EVENT_SCORE_2026-09-21.json").read_text())
    if any(not (HERE / f"EXTENDED_OPENTTGAMES_TEST{index}_EVENT_PREDICTIONS_2026-09-21.json").exists()
           for index in range(1, 8)):
        raise ValueError("all seven per-source event predictions must exist")
    counts = {key: sum(row[key] for row in source_rows.values()) for key in
              ("visible", "detected_visible", "within_10px", "invisible", "rejected_invisible")}
    counts["pooled_visible_detection_rate"] = counts["detected_visible"] / counts["visible"]
    counts["pooled_visible_within_10px_rate"] = counts["within_10px"] / counts["visible"]
    counts["pooled_absence_withheld_rate"] = counts["rejected_invisible"] / counts["invisible"]
    counts["source_macro_visible_within_10px_rate"] = statistics.mean(
        row["within_10px"] / row["visible"] for row in source_rows.values())
    counts["source_macro_absence_withheld_rate"] = statistics.mean(
        row["rejected_invisible"] / row["invisible"]
        for row in source_rows.values() if row["invisible"])
    result = {"sources": list(source_rows), "ball_published_label_totals": counts,
              "per_source_ball": source_rows,
              "event_scores": {tol: event["scores"][tol]["aggregate"] for tol in ("1", "3", "5")},
              "event_per_source_at_3f": event["scores"]["3"]["per_source"]}
    output = HERE / "EXTENDED_OPENTTGAMES_SEVEN_SOURCE_FROZEN_SUMMARY_2026-09-21.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ball": counts, "event_3f": result["event_scores"]["3"]}, indent=2))


if __name__ == "__main__":
    main()
