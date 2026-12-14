from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SKELETON = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a de-identified pose-and-ball GIF for one verified diagnostic.")
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--step", type=int, default=2)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    action = report["action_sequence"]
    pause = action.get("pre_release_motion_pause") or {}
    if pause.get("status") != "FLAGGED":
        raise RuntimeError("Report does not contain a verified pre-release pause")
    release = int(action["release_frame"])
    start = args.start_frame if args.start_frame is not None else max(0, int(pause["start_frame"]) - 16)
    end = args.end_frame if args.end_frame is not None else release + 12
    poses = {
        int(item["frame_index"]): item.get("pose")
        for item in report["p_eye"].get("pose_track") or []
        if item.get("pose")
    }
    balls = {
        int(item["frame_index"]): item
        for item in report["p_eye"].get("track") or []
        if item.get("center_x_px") is not None and item.get("center_y_px") is not None
    }
    selected = [frame for frame in range(start, end + 1, max(1, args.step)) if frame in poses]
    if len(selected) < 8:
        raise RuntimeError("Too few pose frames for GIF")
    points = [point for frame in selected for point in poses[frame]["keypoints"]]
    xs, ys = [float(point[0]) for point in points], [float(point[1]) for point in points]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    source_width, source_height = max(max_x - min_x, 1), max(max_y - min_y, 1)
    canvas, top, bottom, padding = 480, 82, 58, 36
    scale = min((canvas - padding * 2) / source_width, (canvas - top - bottom) / source_height)
    x_offset = (canvas - source_width * scale) / 2 - min_x * scale
    y_offset = top + (canvas - top - bottom - source_height * scale) / 2 - min_y * scale

    def project(point: list[float]) -> tuple[int, int]:
        return round(float(point[0]) * scale + x_offset), round(float(point[1]) * scale + y_offset)

    font = ImageFont.load_default()
    frames = []
    for frame_index in selected:
        in_pause = int(pause["start_frame"]) <= frame_index <= int(pause["end_frame"])
        released = frame_index >= release
        background = "#17130b" if in_pause else "#08121c" if not released else "#071713"
        image = Image.new("RGB", (canvas, canvas), background)
        draw = ImageDraw.Draw(image)
        keypoints = poses[frame_index]["keypoints"]
        confidence = poses[frame_index].get("confidence") or poses[frame_index].get("keypoint_confidence") or [1] * 17
        for first, second in SKELETON:
            if float(confidence[first]) >= 0.25 and float(confidence[second]) >= 0.25:
                draw.line((*project(keypoints[first]), *project(keypoints[second])), fill="#7dd3fc", width=7)
        for index, point in enumerate(keypoints):
            if float(confidence[index]) >= 0.25:
                x, y = project(point)
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#e0f2fe")
        if frame_index in balls:
            x, y = project([balls[frame_index]["center_x_px"], balls[frame_index]["center_y_px"]])
            radius = max(7, round(float(balls[frame_index].get("apparent_short_side_px") or 18) * scale / 2))
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#fb923c", outline="#fed7aa", width=3)
        draw.text((22, 18), "P-SHOT / TEMPO-01", font=font, fill="#f8fafc")
        state = "PAUSE: whole-body motion nearly stops" if in_pause else "RELEASE" if released else "UPWARD DRIVE"
        color = "#fbbf24" if in_pause else "#34d399" if released else "#7dd3fc"
        draw.text((22, 42), state, font=font, fill=color)
        progress_left, progress_right, progress_y = 22, canvas - 22, canvas - 34
        draw.line((progress_left, progress_y, progress_right, progress_y), fill="#334155", width=6)
        progress_x = progress_left + round((frame_index - start) / max(1, end - start) * (progress_right - progress_left))
        draw.ellipse((progress_x - 7, progress_y - 7, progress_x + 7, progress_y + 7), fill=color)
        pause_left = progress_left + round((int(pause["start_frame"]) - start) / max(1, end - start) * (progress_right - progress_left))
        pause_right = progress_left + round((int(pause["end_frame"]) - start) / max(1, end - start) * (progress_right - progress_left))
        draw.line((pause_left, progress_y, pause_right, progress_y), fill="#fbbf24", width=6)
        frames.append(image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = round(1000 * max(1, args.step) / float(report["metadata"].get("fps") or 30))
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True)
    if args.output.stat().st_size < 10_000:
        raise RuntimeError(f"GIF output is unexpectedly small: {args.output}")
    print(json.dumps({
        "output": str(args.output), "frames": len(frames), "bytes": args.output.stat().st_size,
        "pause_frames": [pause["start_frame"], pause["end_frame"]], "release_frame": release,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
