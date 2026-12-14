from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def center(item: dict | None) -> tuple[int, int] | None:
    if not item or item.get("center_x_px") is None or item.get("center_y_px") is None:
        return None
    return int(round(item["center_x_px"])), int(round(item["center_y_px"]))


def annotate(frame, frame_index, track, wrist, relations, rescued, strict, epoch, title, trajectory=None, trusted=None):
    item = track.get(frame_index)
    point = center(item)
    if point:
        cv2.circle(frame, point, 10, (30, 220, 30), 2)
    tail = [center(track.get(index)) for index in range(max(0, frame_index - 10), frame_index + 1)]
    tail = [value for value in tail if value]
    for first, second in zip(tail, tail[1:]):
        cv2.line(frame, first, second, (40, 190, 40), 2)
    trajectory_tail = [center((trajectory or {}).get(index)) for index in range(max(0, frame_index - 10), frame_index + 1)]
    trajectory_tail = [value for value in trajectory_tail if value]
    for first, second in zip(trajectory_tail, trajectory_tail[1:]):
        cv2.line(frame, first, second, (220, 80, 220), 2)
    hand = wrist.get(frame_index)
    if hand:
        hand_point = int(round(hand[0])), int(round(hand[1]))
        cv2.circle(frame, hand_point, 7, (255, 180, 20), 2)
        if point:
            cv2.line(frame, hand_point, point, (255, 180, 20), 1)
    state = (relations.get(frame_index) or {}).get("contact_state", "-")
    provenance = "RESCUED DIRECT" if frame_index in rescued else "PRESERVED X1"
    static_warning = "STATIC/DETACHED" if title.startswith("Frozen") and point and hand and cv2.norm(point, hand_point) > 4 * max(float((item or {}).get("apparent_short_side_px") or 1), 1) else ""
    cv2.putText(frame, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"f{frame_index} {state} {provenance}", (12, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if static_warning:
        cv2.putText(frame, static_warning, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 80, 255), 2, cv2.LINE_AA)
    if epoch[0] is not None and epoch[0] <= frame_index <= epoch[1]:
        cv2.putText(frame, "RELEASE EPOCH", (12, frame.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    if strict is not None and frame_index == strict:
        cv2.putText(frame, "STRICT RELEASE", (frame.shape[1] - 190, frame.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    if frame_index in (trusted or set()):
        cv2.putText(frame, "X4 TRUSTEDFLIGHT", (frame.shape[1] - 205, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 80, 220), 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-x1", required=True, type=Path)
    parser.add_argument("--rescued-x1", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--x4", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--keyframes", required=True, type=Path)
    args = parser.parse_args()
    baseline, rescued, release = load(args.baseline_x1), load(args.rescued_x1), load(args.release)
    x4 = load(args.x4) if args.x4 else {}
    source = Path(release["source_video"])
    baseline_track = {int(item["frame_index"]): item for item in baseline.get("track") or []}
    rescued_track = {int(item["frame_index"]): item for item in rescued.get("track") or []}
    trajectory = {int(item["frame_index"]): item for item in x4.get("track") or []}
    trusted = {int(frame) for frame in (x4.get("trusted_flight_x4") or {}).get("frames") or []}
    human_ball = release.get("human_ball_release") or {}
    relations = {int(item["frame"]): item for item in human_ball.get("contact_state_sequence") or []}
    wrists = {frame: tuple(item["wrist"]) for frame, item in relations.items() if item.get("wrist")}
    rescued_frames = {int(item["frame_index"]) for item in (rescued.get("x2_3_identity_rescue") or {}).get("rescued_frames") or []}
    strict = (human_ball.get("strict_release") or {}).get("frame")
    epoch_payload = release.get("release_epoch") or {}
    epoch = epoch_payload.get("lower_frame"), epoch_payload.get("upper_frame")
    cap = cv2.VideoCapture(str(source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * width, height))
    if not cap.isOpened() or not writer.isOpened():
        raise RuntimeError("Could not open source or visualization output")
    frames = {}
    frame_index = 0
    key_indices = {max(0, int(strict or 0) + offset) for offset in (-6, -3, 0, 3, 6, 9)}
    while True:
        ok, source_frame = cap.read()
        if not ok:
            break
        left, right = source_frame.copy(), source_frame.copy()
        annotate(left, frame_index, baseline_track, wrists, relations, set(), strict, epoch, "Frozen X1 first pass")
        annotate(right, frame_index, rescued_track, wrists, relations, rescued_frames, strict, epoch, "X2.3 identity + X4 trajectory", trajectory, trusted)
        combined = cv2.hconcat([left, right])
        writer.write(combined)
        if frame_index in key_indices:
            frames[frame_index] = cv2.resize(combined, (width, height // 2))
        frame_index += 1
    cap.release()
    writer.release()
    panels = [frames[index] for index in sorted(frames)]
    if panels:
        while len(panels) < 6:
            panels.append(panels[-1].copy())
        sheet = cv2.vconcat([cv2.hconcat(panels[:3]), cv2.hconcat(panels[3:6])])
        if not cv2.imwrite(str(args.keyframes), sheet):
            raise RuntimeError("Could not write keyframe sheet")
    print(json.dumps({"video": str(args.output), "keyframes": str(args.keyframes)}))


if __name__ == "__main__":
    main()
