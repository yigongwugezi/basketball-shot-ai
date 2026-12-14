"""Read-only audit of RacketVision metadata and a few training annotations."""

import csv
import io
import json
from collections import Counter, defaultdict
from urllib.request import urlopen


REVISION = "85157ca21faa2abca96d837dd2b963738029bcc8"
BASE = f"https://huggingface.co/datasets/linfeng302/RacketVision/resolve/{REVISION}/"
SPORTS = ("badminton", "tennis", "tabletennis")


def get(path):
    with urlopen(BASE + path, timeout=30) as response:
        return response.read().decode("utf-8-sig")


def audit():
    info = json.loads(get("annotations/dataset_info.json"))
    clips = info["clips"]
    by_key = {(c["sport"], c["match_id"], c["round_id"]): c for c in clips}
    result = {
        "revision": REVISION,
        "dataset_version": info["dataset_version"],
        "total_clips": len(clips),
        "total_frames": sum(c["frame_number"] for c in clips),
        "all_metadata_annotation_counts_zero": all(
            c["ball_annotated_frames"] == c["racket_annotated_frames"] == 0
            for c in clips
        ),
        "sports": {},
        "training_csv_samples": [],
    }
    for sport in SPORTS:
        splits = {
            name: [tuple(x) for x in json.loads(get(f"{sport}/info/{name}.json"))]
            for name in ("train", "val", "test")
        }
        match_sets = {name: {m for m, _ in pairs} for name, pairs in splits.items()}
        overlap = {
            f"{a}_{b}": sorted(match_sets[a] & match_sets[b])
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        }
        result["sports"][sport] = {
            "clips": {name: len(pairs) for name, pairs in splits.items()},
            "matches": {name: len(matches) for name, matches in match_sets.items()},
            "match_overlap": overlap,
            "missing_metadata_clips": [
                [m, r] for pairs in splits.values() for m, r in pairs
                if (sport, m, r) not in by_key
            ],
            "duplicate_split_clips": len(set().union(*(set(v) for v in splits.values())))
            != sum(map(len, splits.values())),
        }
        # Only inspect training labels; validation/test labels remain unopened.
        for match, rally in splits["train"][:3]:
            path = f"{sport}/all/{match}/csv/{rally}_ball.csv"
            rows = list(csv.DictReader(io.StringIO(get(path))))
            frames = [int(row["Frame"]) for row in rows]
            visible = Counter(row["Visibility"] for row in rows)
            result["training_csv_samples"].append({
                "path": path,
                "clip_frames": by_key[(sport, match, rally)]["frame_number"],
                "rows": len(rows),
                "visibility_counts": dict(visible),
                "first_frame": min(frames) if frames else None,
                "last_frame": max(frames) if frames else None,
                "columns": list(rows[0]) if rows else [],
            })
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
