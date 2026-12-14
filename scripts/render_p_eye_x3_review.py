from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2


STATE_COLORS = {
    "PRE_RELEASE_UNKNOWN": (190, 190, 190),
    "HAND_COUPLED": (0, 215, 255),
    "SEPARATING": (255, 180, 0),
    "FREE_FLIGHT": (80, 220, 100),
    "NEAR_RIM": (255, 90, 220),
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def label(frame, text: str, xy: tuple[int, int], color=(255, 255, 255), scale=0.52) -> None:
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render P-EYE X3.5 state-aware fusion review.")
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result_path = args.result.resolve()
    result = load_json(result_path)
    video_path = Path(result["source_video"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video missing: {video_path}")
    by_frame = {int(item["frame_index"]): item for item in result.get("track") or []}
    strict = (result.get("state_context") or {}).get("strict_release_frame")
    epoch = result.get("release_epoch") or {}
    trusted = result.get("trusted_flight_x3") or {}
    trusted_frames = set(int(frame) for frame in trusted.get("frames") or [])

    output_path = args.output.resolve() if args.output else result_path.with_name("p_eye_x3_v0_5_review.mp4")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output {output_path}")

    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        item = by_frame.get(frame_index)
        if item:
            state = item.get("state") or "UNKNOWN"
            color = STATE_COLORS.get(state, (255, 255, 255))
            cx, cy = item.get("center_x_px"), item.get("center_y_px")
            if cx is not None and cy is not None:
                p = (int(round(float(cx))), int(round(float(cy))))
                cv2.circle(frame, p, 12, color, 2)
                cv2.line(frame, (p[0] - 18, p[1]), (p[0] + 18, p[1]), color, 1)
                cv2.line(frame, (p[0], p[1] - 18), (p[0], p[1] + 18), color, 1)
            label(frame, f"f{frame_index:03d}  {state}", (12, 28), color, 0.60)
            label(
                frame,
                f"decision={item.get('decision_status')}  origin={item.get('selection_origin')}  override={item.get('override_confirmation')}",
                (12, 52),
                (240, 240, 240),
                0.42,
            )
            components = item.get("evidence_components") or {}
            label(
                frame,
                f"motion={components.get('motion')} hand={components.get('hand')} sep={components.get('separation')} phys={components.get('physics')}",
                (12, 74),
                (220, 220, 220),
                0.42,
            )
        else:
            label(frame, f"f{frame_index:03d}", (12, 28))

        tags = []
        if strict is not None and frame_index == int(strict):
            tags.append("STRICT_RELEASE")
        lower, upper = epoch.get("lower_frame"), epoch.get("upper_frame")
        if lower is not None and upper is not None and int(lower) <= frame_index <= int(upper):
            tags.append("RELEASE_EPOCH")
        if frame_index in trusted_frames:
            tags.append("TRUSTED_FLIGHT_X3")
        if item and item.get("decision_status") == "AMBIGUOUS":
            tags.append("AMBIGUOUS")
        if item and (item.get("evidence_components") or {}).get("reacquisition") == 1.0:
            tags.append("REACQUIRED")
        if tags:
            label(frame, " | ".join(tags), (12, height - 18), (0, 255, 255), 0.54)
        writer.write(frame)
        frame_index += 1

    cap.release()
    writer.release()
    print(str(output_path))


if __name__ == "__main__":
    main()
