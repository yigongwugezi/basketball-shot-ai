"""Resume SAM2++ frame-level probes for the frozen ClaimTrack selection."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--probe-script", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.selection.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(args.repo)
    log_path = args.output_dir / "batch.log"

    for split, videos in protocol["selected"].items():
        for video in videos:
            video_id, expected = video["video_id"], video["frames"]
            frame_dir = args.data_root / "JPEGImages" / video_id
            actual = len(list(frame_dir.glob("*"))) if frame_dir.exists() else 0
            if actual != expected:
                print(f"defer {split} {video_id}: {actual}/{expected} frames", flush=True)
                continue
            for task in ("mask", "box", "point"):
                output = args.output_dir / f"{video_id}_{task}.jsonl"
                if output.exists():
                    lines = output.read_text(encoding="utf-8").splitlines()
                    complete = len(lines) >= expected
                    current_schema = bool(lines) and "predicted_mask_box_xyxy" in json.loads(lines[0])
                    if complete and current_schema:
                        print(f"skip {split} {video_id} {task}", flush=True)
                        continue
                command = [
                    sys.executable,
                    str(args.probe_script),
                    "--data-root",
                    str(args.data_root),
                    "--video-id",
                    video_id,
                    "--task",
                    task,
                    "--checkpoint",
                    str(args.checkpoint),
                    "--output",
                    str(output),
                ]
                print(f"run {split} {video_id} {task}", flush=True)
                with log_path.open("a", encoding="utf-8") as log:
                    result = subprocess.run(
                        command,
                        cwd=args.repo,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                if result.returncode:
                    raise SystemExit(f"failed {video_id} {task}; see {log_path}")
                print(f"done {split} {video_id} {task}", flush=True)


if __name__ == "__main__":
    main()
