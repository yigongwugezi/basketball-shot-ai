"""Select calibration events with a strict NCC endpoint oracle for construction auditing."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from experiment_itto_reacquisition_certificate import extract_events, load_pair
from probe_itto_reacquisition_hypothesis_expansion import proposals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    source = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]["train"]
    selected = []
    counts = {}
    for video_row in source:
        video_id = video_row["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        query_frame = cv2.imread(str(args.frames_root / video_id / "00000.jpg"))
        query_frame = cv2.resize(query_frame, (256, 256), interpolation=cv2.INTER_AREA)
        eligible = []
        for event in extract_events(video_id, arrays):
            if min(event["errors"]["cotracker"], event["errors"]["tapir"]) <= 16:
                continue
            track, frame = event["track"], event["frame"]
            target = cv2.imread(str(args.frames_root / video_id / f"{frame:05d}.jpg"))
            target = cv2.resize(target, (256, 256), interpolation=cv2.INTER_AREA)
            found = proposals(query_frame, target, arrays["human"][track, 0])
            if found and min(np.linalg.norm(p["xy"] - arrays["human"][track, frame]) for p in found) <= 8:
                digest = hashlib.sha256(f"itto-strict-candidate-dev-v1|{video_id}|{track}|{frame}".encode()).hexdigest()
                eligible.append({"video": video_id, "track": track, "frame": frame, "hash": digest})
        counts[video_id] = len(eligible)
        selected.extend(sorted(eligible, key=lambda x: x["hash"])[:2])
    args.output.write_text(json.dumps({
        "protocol": "ITTO_STRICT_CANDIDATE_CONSTRUCTION_DEV_V1",
        "role": "GT-conditioned development feasibility audit; never method performance",
        "selection_rule": "Eight calibration videos; all-wrong reacquisition; top-20 label-free NCC has endpoint <=8px GT; SHA256 sort per video, first two.",
        "eligible_counts_by_video": counts, "selected": selected,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eligible_counts_by_video": counts, "selected": len(selected)}))


if __name__ == "__main__":
    main()
