"""Capture product detector candidates for three existing cross-source regressions."""

import hashlib
import json
from pathlib import Path

from backend.main import build_dense_ball_observations, video_metadata
from research.snapshot_clean25_candidates import candidate


ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(r"local/data/benchmarks/P-EYE-01/V5_CROSS_SOURCE_REGRESSION")
RELEASES = {"SRC_DAY25": 100, "SRC_IMMERSIVE_NIGHT": 106, "SRC_BV1UG_PORTRAIT": 116}
OUTPUT = ROOT / "artifacts" / "product_ball_candidates_cross_source_20260921.json"


def main():
    result = {}
    for name, release in RELEASES.items():
        manifest = json.loads((BENCH / name / "canonical_manifest.json").read_text(encoding="utf-8"))
        video = Path(manifest["case_video"])
        digest = hashlib.sha256(video.read_bytes()).hexdigest()
        if digest != manifest["case_video_sha256"]:
            raise ValueError(f"Source video changed: {name}")
        meta = video_metadata(video)
        evidence = build_dense_ball_observations(
            video, meta, [{"key": "release", "frame_index": release}],
        )
        result[name] = {
            "source_id": name,
            "clip_sha256": digest,
            "release_candidate_frame": release,
            "scanned_frames": len(evidence.frames),
            "fps": meta["fps"], "width": meta["width"], "height": meta["height"],
            "frames": [
                {
                    "frame": frame.frame_index,
                    "general": [candidate(item) for item in frame.general_ball_candidates],
                    "specialist": [candidate(item) for item in frame.release_ball_candidates],
                }
                for frame in evidence.frames
                if frame.general_ball_candidates or frame.release_ball_candidates
            ],
        }
        print(name, len(result[name]["frames"]), flush=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
