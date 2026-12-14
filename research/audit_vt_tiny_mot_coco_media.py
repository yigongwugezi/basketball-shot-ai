"""Audit author's VT-Tiny-MOT images and COCO track IDs across modalities."""

import collections
import hashlib
import json
import math
import zipfile
from pathlib import Path

ROOT = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
OUT = Path(__file__).with_name("vt_tiny_mot_coco_media_audit_2026-09-23.json")


def percentile(values, q):
    return sorted(values)[int((len(values) - 1) * q)] if values else None


def audit():
    result = {"source": "https://github.com/xuqingyu26/HGTMT", "archive_sha256":
              hashlib.file_digest(ROOT.open("rb"), "sha256").hexdigest(), "splits": {}}
    with zipfile.ZipFile(ROOT) as archive:
        zip_names = set(archive.namelist())
        for split in ("train", "test"):
            presence = {}
            split_out = {}
            for modality in ("00", "01"):
                name = f"VT-Tiny-MOT/annotations/instances_{modality}_{split}2017.json"
                raw = archive.read(name)
                doc = json.loads(raw)
                images = {item["id"]: item for item in doc["images"]}
                missing_media = [item["file_name"] for item in images.values() if
                                 f"VT-Tiny-MOT/{split}2017/{item['file_name']}" not in zip_names]
                if missing_media:
                    raise ValueError((name, "missing images", missing_media[:3]))
                frames_by_video = collections.defaultdict(set)
                for item in images.values():
                    video, mod, filename = item["file_name"].split("/")
                    if mod != modality or item["mot_frame_id"] != int(filename.split(".")[0]):
                        raise ValueError((name, item))
                    frames_by_video[video].add(item["mot_frame_id"])
                for video, frames in frames_by_video.items():
                    if frames != set(range(min(frames), max(frames) + 1)):
                        raise ValueError((name, video, "noncontinuous image frames"))
                tracks = collections.defaultdict(list)
                label_by_video_frame_track = {}
                tiny = 0
                invalid_boxes = 0
                duplicate_track_frames = 0
                for item in doc["annotations"]:
                    image = images[item["image_id"]]
                    video = image["file_name"].split("/")[0]
                    x, y, w, h = item["bbox"]
                    if not (w > 0 and h > 0 and 0 <= x < image["width"] and
                            0 <= y < image["height"] and x + w <= image["width"] and
                            y + h <= image["height"]):
                        invalid_boxes += 1
                    key = (video, image["mot_frame_id"], item["track_id"])
                    if key in label_by_video_frame_track:
                        duplicate_track_frames += 1
                        continue
                    label_by_video_frame_track[key] = (x, y, w, h, item["category_id"])
                    tracks[(video, item["track_id"])].append(image["mot_frame_id"])
                    tiny += w < 16 and h < 16
                gaps = [(video, track_id, a, b) for (video, track_id), frames in tracks.items()
                        for a, b in zip(sorted(frames), sorted(frames)[1:]) if b - a > 1]
                presence[modality] = (label_by_video_frame_track, gaps)
                split_out[modality] = {
                    "json_sha256": hashlib.sha256(raw).hexdigest(),
                    "videos": len(frames_by_video), "frames": len(images),
                    "annotations": len(doc["annotations"]), "tracks": len(tracks),
                    "tiny_both_lt16": tiny, "invalid_boxes": invalid_boxes,
                    "duplicate_track_frames": duplicate_track_frames, "id_gaps": len(gaps),
                    "id_gaps_ge5": sum(b-a-1 >= 5 for _, _, a, b in gaps),
                    "video_names": sorted(frames_by_video),
                }
            left, left_gaps = presence["00"]
            right, right_gaps = presence["01"]
            common = set(left) & set(right)
            distances = []
            category_disagreements = 0
            for key in common:
                x, y, w, h, category = left[key]
                ox, oy, ow, oh, other_category = right[key]
                distances.append(math.hypot(x+w/2-ox-ow/2, y+h/2-oy-oh/2))
                category_disagreements += category != other_category
            cross = {"same_track_frame_pairs": len(common),
                     "category_disagreements": category_disagreements,
                     "center_distance_px_p50_p90_p99": [percentile(distances, q) for q in (0.5, 0.9, 0.99)]}
            for modality, gaps, other in (("00", left_gaps, right), ("01", right_gaps, left)):
                cross[modality+"_gap_other_witness_any"] = sum(
                    any((video, f, tid) in other for f in range(a+1, b))
                    for video, tid, a, b in gaps)
                cross[modality+"_gap_ge5_other_witness_any"] = sum(
                    b-a-1 >= 5 and any((video, f, tid) in other for f in range(a+1, b))
                    for video, tid, a, b in gaps)
                cross[modality+"_gap_ge5_other_witness_any_videos"] = len({
                    video for video, tid, a, b in gaps if b-a-1 >= 5 and
                    any((video, f, tid) in other for f in range(a+1, b))})
                cross[modality+"_gap_other_witness_all"] = sum(
                    all((video, f, tid) in other for f in range(a+1, b))
                    for video, tid, a, b in gaps)
                cross[modality+"_gap_ge5_other_witness_all_examples"] = [
                    {"video": video, "track_id": tid, "last_seen_frame": a,
                     "next_seen_frame": b}
                    for video, tid, a, b in gaps if b-a-1 >= 5 and
                    all((video, f, tid) in other for f in range(a+1, b))][:10]
            split_out["cross_modal"] = cross
            result["splits"][split] = split_out
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({s: {m: {k: v for k, v in d.items() if k != "video_names"}
                           for m, d in details.items()}
                      for s, details in result["splits"].items()}, indent=2))


if __name__ == "__main__":
    audit()
