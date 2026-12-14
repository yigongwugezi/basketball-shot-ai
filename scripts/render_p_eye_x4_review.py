from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def label(frame, text: str, xy: tuple[int, int], color=(255, 255, 255), scale=0.48) -> None:
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render P-EYE X4 trajectory-kinematic review.")
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--x3", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result_path = args.result.resolve()
    result = load_json(result_path)
    x3_path = args.x3.resolve() if args.x3 else Path(result["x3_result"])
    x3 = load_json(x3_path)
    video_path = Path(result["source_video"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video missing: {video_path}")

    x4_by_frame = {int(item["frame_index"]): item for item in result.get("track") or []}
    x3_by_frame = {int(item["frame_index"]): item for item in x3.get("track") or []}
    seed_frames = set(int(frame) for frame in (result.get("seed_prior") or {}).get("support_frames") or [])
    accepted_frames = {
        int(frame)
        for segment in (result.get("correction_diagnostics") or {}).get("accepted_segments") or []
        for frame in segment.get("frames") or []
    }
    corr = result.get("correction_diagnostics") or {}
    interpolated_frames = set(int(frame) for frame in corr.get("interpolated_frames") or [])
    interpolated_frames.update(int(frame) for frame in corr.get("kinematic_outlier_quarantine_frames") or [])
    interpolated_frames.update(int(frame) for frame in corr.get("static_island_quarantine_frames") or [])
    strict = (result.get("summary") or {}).get("strict_release_frame")

    output_path = args.output.resolve() if args.output else result_path.with_name("p_eye_x4_v0_review.mp4")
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

    trail: list[tuple[int, int]] = []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        x3_item = x3_by_frame.get(frame_index) or {}
        x4_item = x4_by_frame.get(frame_index) or {}
        x3x, x3y = x3_item.get("center_x_px"), x3_item.get("center_y_px")
        x4x, x4y = x4_item.get("center_x_px"), x4_item.get("center_y_px")

        if x3x is not None and x3y is not None:
            p3 = (int(round(float(x3x))), int(round(float(x3y))))
            cv2.circle(frame, p3, 8, (190, 190, 190), 1)
            cv2.line(frame, (p3[0] - 10, p3[1]), (p3[0] + 10, p3[1]), (190, 190, 190), 1)
        if x4x is not None and x4y is not None:
            p4 = (int(round(float(x4x))), int(round(float(x4y))))
            color = (0, 255, 255) if frame_index in interpolated_frames else (80, 230, 90)
            cv2.circle(frame, p4, 12, color, 2)
            cv2.line(frame, (p4[0] - 18, p4[1]), (p4[0] + 18, p4[1]), color, 1)
            cv2.line(frame, (p4[0], p4[1] - 18), (p4[0], p4[1] + 18), color, 1)
            trail.append(p4)
            trail = trail[-12:]
        else:
            trail = trail[-8:]
        for a, b in zip(trail, trail[1:]):
            cv2.line(frame, a, b, (80, 230, 90), 1)

        label(frame, f"f{frame_index:03d} X4={x4_item.get('selection_origin')} type={x4_item.get('observation_type')}", (12, 28))
        diag = x4_item.get("x4_kinematic") or {}
        label(
            frame,
            f"2nd={diag.get('second_order_score')} residSS={diag.get('second_order_residual_short_sides')} speed={diag.get('speed_score')} static={diag.get('static_lock_risk')}",
            (12, 50),
            (220, 220, 220),
            0.40,
        )
        tags = []
        if frame_index in seed_frames:
            tags.append("X4_SEED")
        if frame_index in accepted_frames:
            tags.append("X4_OVERRIDE")
        if frame_index in interpolated_frames:
            tags.append("X4_INTERP")
        if strict is not None and frame_index == int(strict):
            tags.append("STRICT_RELEASE")
        if tags:
            label(frame, " | ".join(tags), (12, height - 18), (0, 255, 255), 0.52)
        writer.write(frame)
        frame_index += 1

    cap.release()
    writer.release()
    print(str(output_path))


if __name__ == "__main__":
    main()
