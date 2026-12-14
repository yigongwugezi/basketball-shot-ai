from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


DEFAULT_PAIRS = (32, 33, 34, 39, 41, 44, 45, 46, 48, 49, 50, 51, 52, 53, 54, 55)


def find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def crop_around_release(video: Path, report: Path, output: Path, before: float, after: float) -> dict:
    payload = json.loads(report.read_text(encoding="utf-8"))
    release_frame = int(payload["action_sequence"]["release_frame"])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or payload["metadata"].get("fps") or 30)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, release_frame - round(before * fps))
    end_frame = min(total_frames - 1, release_frame + round(after * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"Cannot read frame {start_frame} from {video}")
    height, width = frame.shape[:2]
    scale = min(1.0, 720 / width)
    size = (round(width * scale) // 2 * 2, round(height * scale) // 2 * 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create {output}")
    sampled = []
    frame_index = start_frame
    while ok and frame_index <= end_frame:
        rendered = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        writer.write(rendered)
        if (frame_index - start_frame) % max(1, round(fps * 0.25)) == 0:
            thumb = cv2.resize(rendered, (240, round(rendered.shape[0] * 240 / rendered.shape[1])))
            cv2.rectangle(thumb, (0, 0), (112, 26), (255, 255, 255), -1)
            relative = (frame_index - release_frame) / fps
            cv2.putText(thumb, f"{relative:+.2f}s", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            sampled.append(thumb)
        ok, frame = cap.read()
        frame_index += 1
    writer.release()
    cap.release()
    if not sampled or not output.exists() or output.stat().st_size < 10_000:
        raise RuntimeError(f"Invalid output for {video}")
    columns = 4
    cell_height = max(item.shape[0] for item in sampled)
    sheet = np.full((math.ceil(len(sampled) / columns) * cell_height, columns * 240, 3), 22, dtype=np.uint8)
    for index, item in enumerate(sampled):
        row, column = divmod(index, columns)
        sheet[row * cell_height : row * cell_height + item.shape[0], column * 240 : (column + 1) * 240] = item
    sheet_path = output.with_suffix(".jpg")
    if not cv2.imwrite(str(sheet_path), sheet):
        raise RuntimeError(f"Cannot create {sheet_path}")
    return {
        "video": str(video),
        "report": str(report),
        "clip": str(output),
        "sheet": str(sheet_path),
        "source_release_frame": release_frame,
        "source_release_seconds": round(release_frame / fps, 3),
        "source_start_frame": start_frame,
        "source_end_frame": end_frame,
        "fps": round(fps, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build short human-review windows around the system release candidate.")
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", nargs="*", type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--before", type=float, default=2.0)
    parser.add_argument("--after", type=float, default=2.0)
    args = parser.parse_args()
    rows = []
    for pair in args.pairs:
        prefix = f"PAIR_{pair:03d}_*"
        video = find_one(args.videos, f"{prefix}.mp4")
        report = find_one(args.reports, f"{prefix}.json")
        target = args.output / f"PAIR_{pair:03d}_candidate.mp4"
        rows.append(crop_around_release(video, report, target, args.before, args.after))
        print(f"PAIR_{pair:03d}: {rows[-1]['source_release_seconds']:.2f}s")
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps({"clips": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(rows) == len(args.pairs) and all(Path(row["sheet"]).exists() for row in rows)
    print(json.dumps({"clips": len(rows), "manifest": str(manifest)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
