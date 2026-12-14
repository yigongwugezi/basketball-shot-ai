from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def draw_label(
    frame,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    *,
    scale: float = 0.55,
) -> None:
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render P-EYE X2 Human-Ball / ReleaseEpoch / TrustedFlight review."
    )
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result_path = args.result.resolve()
    result = load_json(result_path)
    video_path = Path(result["source_video"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video missing: {video_path}")

    human_ball = result["human_ball_release"]
    state_by_frame = {
        int(item["frame"]): item
        for item in human_ball.get("contact_state_sequence") or []
    }
    last_contact = (
        human_ball.get("supporting_evidence") or {}
    ).get("last_likely_contact_frame")
    strict_release = (
        human_ball.get("strict_release") or {}
    ).get("frame")

    epoch = result.get("release_epoch") or {}
    epoch_lower = epoch.get("lower_frame")
    epoch_upper = epoch.get("upper_frame")

    trusted = result.get("trusted_flight") or {}
    trusted_frames = set(int(v) for v in (trusted.get("frames") or []))

    output_path = (
        args.output.resolve()
        if args.output
        else result_path.with_name("p_eye_x2_review.mp4")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open output video: {output_path}")

    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        relation = state_by_frame.get(frame_index)
        if relation:
            ball_center = relation.get("ball_center")
            wrist = relation.get("wrist")
            bbox = relation.get("ball_bbox")

            if bbox is not None:
                x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 215, 255), 1)
            if ball_center is not None:
                bx, by = [int(round(float(v))) for v in ball_center]
                cv2.circle(frame, (bx, by), 10, (0, 0, 255), 2)
            if wrist is not None:
                wx, wy = [int(round(float(v))) for v in wrist]
                cv2.circle(frame, (wx, wy), 7, (0, 255, 0), 2)
                if ball_center is not None:
                    bx, by = [int(round(float(v))) for v in ball_center]
                    cv2.line(frame, (wx, wy), (bx, by), (255, 255, 0), 1)

            draw_label(
                frame,
                f"f{frame_index:03d}  ball={relation.get('ball_status')}  contact={relation.get('contact_state')}",
                (12, 28),
                (255, 255, 255),
            )
            distance = relation.get("wrist_ball_distance_diameters")
            reliability = relation.get("evidence_reliability")
            draw_label(
                frame,
                f"d={distance} diam  rel={reliability}",
                (12, 52),
                (230, 230, 230),
                scale=0.48,
            )
        else:
            draw_label(
                frame,
                f"f{frame_index:03d}",
                (12, 28),
                (255, 255, 255),
            )

        tags: list[str] = []
        if frame_index == last_contact:
            tags.append("LAST_LIKELY_CONTACT")
        if frame_index == strict_release:
            tags.append("STRICT_RELEASE")
        if (
            epoch_lower is not None
            and epoch_upper is not None
            and int(epoch_lower) <= frame_index <= int(epoch_upper)
        ):
            tags.append("RELEASE_EPOCH")
        if frame_index in trusted_frames:
            tags.append("TRUSTED_FLIGHT")

        if tags:
            draw_label(
                frame,
                " | ".join(tags),
                (12, height - 18),
                (0, 255, 255),
                scale=0.58,
            )

        writer.write(frame)
        frame_index += 1

    capture.release()
    writer.release()
    print(str(output_path))


if __name__ == "__main__":
    main()
