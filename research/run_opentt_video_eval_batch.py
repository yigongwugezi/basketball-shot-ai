"""Run the frozen visual baseline on selected published test videos."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).parent
REPO = Path(r"local/data/public_data/downloads/extended_openttgames_repo")
GPU_PYTHON = Path(r"local/data/envs/product-gpu-eval/Scripts/python.exe")
METADATA = HERE / "EXTENDED_OPENTTGAMES_VIDEO_METADATA_2026-09-21.json"
FROZEN = {
    "run_opentt_balltrack_dense.py": "253fad67d2a885c5459c9e5294829cf06cf85feefe6385cb354691ad4f723b5d",
    "detect_opentt_strokes_from_balltrack.py": "13ff7b2cb4155c71fb1036dbef9962fead27cf5851c7a4f3afc5a8a599c84204",
}


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def paths(source):
    key = source.replace("_", "").upper()
    return (HERE / f"EXTENDED_OPENTTGAMES_BALLTRACK_{key}_DENSE_2026-09-21.json",
            HERE / f"EXTENDED_OPENTTGAMES_BALLTRACK_{key}_DENSE_SCORE_2026-09-21.json",
            HERE / f"EXTENDED_OPENTTGAMES_{key}_EVENT_PREDICTIONS_2026-09-21.json",
            HERE / f"EXTENDED_OPENTTGAMES_{key}_EVENT_TRACE_2026-09-21.json")


def score_available():
    predictions = [paths(f"test_{index}")[2] for index in range(1, 8)
                   if paths(f"test_{index}")[2].exists()]
    combined = HERE / "EXTENDED_OPENTTGAMES_ALL_AVAILABLE_EVENT_PREDICTIONS_2026-09-21.json"
    run(sys.executable, HERE / "combine_opentt_event_predictions.py", *predictions,
        "--output", combined)
    run(sys.executable, HERE / "score_extended_openttgames_events.py", REPO,
        "--video-metadata", METADATA, "--predictions", combined,
        "--output", HERE / "EXTENDED_OPENTTGAMES_ALL_AVAILABLE_EVENT_SCORE_2026-09-21.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", choices=[f"test_{index}" for index in range(1, 8)])
    args = parser.parse_args()
    for filename, expected in FROZEN.items():
        if hashlib.sha256((HERE / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"frozen method changed: {filename}")
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    for source in args.sources:
        video = REPO / f"{source}.mp4"
        if video.stat().st_size != metadata[source]["bytes"]:
            raise ValueError(f"video size mismatch: {source}")
        dense, ball_score, event_predictions, trace = paths(source)
        if dense.exists():
            result = json.loads(dense.read_text(encoding="utf-8"))
            if result["decoded_frames"] != metadata[source]["frames"] or len(result["predictions"]) != result["decoded_frames"]:
                raise ValueError(f"incomplete dense output: {source}")
            print("reuse dense", source, flush=True)
        else:
            print("run dense", source, flush=True)
            run(GPU_PYTHON, HERE / "run_opentt_balltrack_dense.py", "--video", video,
                "--output", dense)
        labels = REPO / "data" / "raw" / "ball_data" / "test" / f"{source}.json"
        run(sys.executable, HERE / "score_opentt_balltrack_dense.py", dense, labels,
            "--output", ball_score)
        run(sys.executable, HERE / "detect_opentt_strokes_from_balltrack.py", dense,
            "--source", source, "--output", event_predictions, "--trace-output", trace)
        score_available()
        print("finished", source, flush=True)


if __name__ == "__main__":
    main()
