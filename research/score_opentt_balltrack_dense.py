"""Score dense video ball predictions on released sparse ball labels."""

import argparse
import json
import math
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dense_json")
    parser.add_argument("ball_labels")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    dense = json.loads(Path(args.dense_json).read_text(encoding="utf-8"))
    rows = dense["predictions"]
    labels = json.loads(Path(args.ball_labels).read_text(encoding="utf-8"))
    if len(rows) != dense["decoded_frames"] or any(row["frame"] != i for i, row in enumerate(rows)):
        raise ValueError("dense output must include every frame exactly once")
    details = []
    for frame_string, point in labels.items():
        frame = int(frame_string)
        if frame < 0 or frame >= len(rows):
            raise ValueError(f"label outside decoded video: {frame}")
        prediction = rows[frame]
        visible = point["x"] >= 0 and point["y"] >= 0
        detected = prediction["x"] is not None and prediction["y"] is not None
        error = (math.hypot(prediction["x"] - point["x"], prediction["y"] - point["y"])
                 if visible and detected else None)
        details.append({"frame": frame, "visible": visible, "detected": detected,
                        "error_px": error})
    visible = [row for row in details if row["visible"]]
    invisible = [row for row in details if not row["visible"]]
    errors = [row["error_px"] for row in visible if row["error_px"] is not None]
    result = {"visible": len(visible), "detected_visible": len(errors),
              "within_10px": sum(error <= 10 for error in errors),
              "invisible": len(invisible),
              "rejected_invisible": sum(not row["detected"] for row in invisible),
              "mean_error_detected_px": statistics.mean(errors) if errors else None,
              "median_error_detected_px": statistics.median(errors) if errors else None,
              "max_error_detected_px": max(errors, default=None), "details": details}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in result.items() if key != "details"})


if __name__ == "__main__":
    main()
