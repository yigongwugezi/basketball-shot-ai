"""Check whether Purdue's public NPS-Drones labels support tiny returns."""

import hashlib
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path


ARCHIVE = Path(r"local/data/public_data/NPS_Drones_Annotation_v2.zip")
OUT = Path(__file__).with_name("nps_drones_public_label_audit_2026-09-23.json")


def main():
    results = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        qa = json.loads(archive.read("Video_Annotation-v2/refined_gt/qa_summary.json"))
        names = sorted(n for n in archive.namelist()
                       if n.startswith("Video_Annotation-v2/refined_gt/Clip_")
                       and n.endswith("_refined.txt"))
        for name in names:
            clip = Path(name).name.replace("_refined.txt", "")
            tracks = defaultdict(list)
            tiny_rows = uncertain_rows = rows = 0
            for line in archive.read(name).decode("utf-8").splitlines():
                values = line.split(",")
                frame, identity = int(values[0]), int(values[1])
                width, height, confidence = map(float, values[4:7])
                rows += 1
                tiny_rows += width > 0 and height > 0 and math.hypot(width, height) < 10
                uncertain_rows += confidence < 1
                tracks[identity].append((frame, width, height, confidence))
            gaps = []
            for identity, observations in tracks.items():
                observations.sort()
                for before, after in zip(observations, observations[1:]):
                    if after[0] > before[0] + 1:
                        gaps.append({"track_id": identity, "last_before": before[0],
                                     "first_after": after[0], "missing_frames": after[0] - before[0] - 1,
                                     "tiny_return_diagonal_lt10": after[1] > 0 and after[2] > 0
                                     and math.hypot(after[1], after[2]) < 10})
            results.append({"clip": clip, "label_rows": rows, "tracks": len(tracks),
                            "tiny_visible_rows_diagonal_lt10": tiny_rows,
                            "confidence_lt1_rows": uncertain_rows, "gaps": gaps,
                            "qa_n_frames": qa[clip]["n_frames"],
                            "qa_frames_recovered_by_interpolation": qa[clip]["frames_recovered_by_interpolation"]})
    result = {"source": "https://engineering.purdue.edu/~bouman/UAV_Dataset/",
              "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
              "clips": len(results), "qa_frames": sum(r["qa_n_frames"] for r in results),
              "label_rows": sum(r["label_rows"] for r in results),
              "tiny_visible_rows_diagonal_lt10": sum(r["tiny_visible_rows_diagonal_lt10"] for r in results),
              "qa_frames_recovered_by_interpolation": sum(r["qa_frames_recovered_by_interpolation"] for r in results),
              "confidence_lt1_rows": sum(r["confidence_lt1_rows"] for r in results),
              "track_gaps": sum(len(r["gaps"]) for r in results),
              "clips_with_track_gaps": sum(bool(r["gaps"]) for r in results),
              "tiny_gap_returns_diagonal_lt10": sum(g["tiny_return_diagonal_lt10"]
                                                    for r in results for g in r["gaps"]),
              "per_clip": results}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_clip"}, indent=2))


if __name__ == "__main__":
    main()
