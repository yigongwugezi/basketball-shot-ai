"""Run pinned public BallTrack on all paired public amateur clips and score labels."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--video-qa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = json.loads(args.pairs.read_text())["domains"]
    video_qa = json.loads(args.video_qa.read_text())
    video_meta = {r["video"]: r for rows in video_qa.values() for r in rows}
    output_rows = []
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(args.archives / f"{domain}.zip") as archive:
            for item in pairs[domain]["clips"]:
                if not item["hit_file"] or not item["ball_file"]:
                    continue
                match = Path(item["match"]).name
                stem = Path(item["video"]).stem
                local = args.scratch / domain / match / f"{stem}.mp4"
                dense_path = local.with_name(f"{stem}_balltrack.json")
                if not dense_path.exists():
                    subprocess.run([sys.executable, str(Path(__file__).with_name("run_opentt_balltrack_dense.py")),
                                    "--video", str(local), "--output", str(dense_path)], check=True)
                dense = json.loads(dense_path.read_text())["predictions"]
                meta = video_meta[item["video"]]
                width, height = meta["resolution"]
                ball_rows = list(csv.DictReader(io.StringIO(archive.read(item["ball_file"]).decode("utf-8-sig"))))
                hit_rows = list(csv.DictReader(io.StringIO(archive.read(item["hit_file"]).decode("utf-8-sig"))))
                hit_frames = {int(r["frame"]) for r in hit_rows if int(r["player_hit"]) > 0}
                scores = {}
                for shift in (-2, -1, 0, 1, 2):
                    visible, detected, within10, absent, rejected, hit_visible, hit_within10 = (0,) * 7
                    for row in ball_rows:
                        frame = int(row["Frame"])
                        pred_frame = frame + shift
                        pred = dense[pred_frame] if 0 <= pred_frame < len(dense) else None
                        xy = None if pred is None or pred["x"] is None else np.array(
                            [pred["x"] * width / 1920, pred["y"] * height / 1080])
                        if int(row["Visibility"]) == 1:
                            visible += 1
                            if frame in hit_frames:
                                hit_visible += 1
                            if xy is not None:
                                detected += 1
                                good = np.linalg.norm(xy - np.array([float(row["X"]), float(row["Y"])])) <= 10
                                within10 += int(good)
                                hit_within10 += int(good and frame in hit_frames)
                        else:
                            absent += 1
                            rejected += int(xy is None)
                    scores[str(shift)] = {"visible": visible, "detected": detected,
                                          "within10": within10, "absent": absent,
                                          "rejected": rejected, "hit_visible": hit_visible,
                                          "hit_within10": hit_within10}
                digest = hashlib.sha256()
                with dense_path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1 << 20), b""):
                        digest.update(chunk)
                result = {"domain": domain, "match": match, "video": item["video"],
                          "decoded_frames": len(dense), "scores": scores,
                          "dense_sha256": digest.hexdigest()}
                output_rows.append(result)
                print(domain, match, stem, scores["0"], flush=True)
    per_match = defaultdict(list)
    for row in output_rows:
        per_match[(row["domain"], row["match"])].append(row)
    summary = {}
    for shift in ("-2", "-1", "0", "1", "2"):
        totals = {key: sum(r["scores"][shift][key] for r in output_rows)
                  for key in ("visible", "detected", "within10", "absent", "rejected", "hit_visible", "hit_within10")}
        match_rates = []
        for group in per_match.values():
            visible = sum(r["scores"][shift]["visible"] for r in group)
            within = sum(r["scores"][shift]["within10"] for r in group)
            match_rates.append(within/visible)
        summary[shift] = {**totals, "within10_match_macro": float(np.mean(match_rates))}
    args.output.write_text(json.dumps({"protocol": "public_amateur_balltrack_external_freeze_2026-09-24.json",
                                      "summary": summary, "per_video": output_rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary["0"]), flush=True)


if __name__ == "__main__":
    main()
