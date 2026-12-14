"""Screen public training/test videos for re-encoded near-duplicates."""

import json
import csv
import io
import zipfile
from pathlib import Path

import cv2


TRAIN = Path(r"local/data/public_data/downloads/Shuttlecock-Trajectory-Dataset")
TEST = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924/tracknetv3_eval")
OUT = Path(__file__).with_name("public_video_visual_overlap_2026-09-24.json")


def frame_hashes(path):
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hashes = []
    for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round((count - 1) * fraction))
        ok, image = cap.read()
        if not ok:
            raise RuntimeError((path, fraction))
        gray = cv2.cvtColor(cv2.resize(image, (9, 8)), cv2.COLOR_BGR2GRAY)
        hashes.append(sum(int(bit) << index for index, bit in enumerate((gray[:, 1:] > gray[:, :-1]).flat)))
    cap.release()
    return hashes


train_files = sorted(TRAIN.glob("*/match*/video/*.mp4"))
test_files = []
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(TEST.parent / f"{domain}.zip") as archive:
        for name in archive.namelist():
            if "/player_hit/" not in name or not name.endswith(".csv"):
                continue
            if any(int(row["player_hit"]) > 0 for row in csv.DictReader(
                    io.StringIO(archive.read(name).decode("utf-8-sig")))):
                prefix, filename = name.split("/player_hit/")
                test_files.append(TEST / prefix.split("/")[1] /
                                  (filename.removesuffix(".mp4_player_hit.csv") + ".mp4"))
test_files.sort()
assert len(train_files) == 201 and len(test_files) == 18, (len(train_files), len(test_files))
train_hashes = {str(path): frame_hashes(path) for path in train_files}
test_hashes = {str(path): frame_hashes(path) for path in test_files}
ranked = []
for test_path, test_values in test_hashes.items():
    for train_path, train_values in train_hashes.items():
        distances = sorted((a ^ b).bit_count() for a in test_values for b in train_values)
        ranked.append({"test": test_path, "train": train_path,
                       "min_dhash_distance": distances[0],
                       "pairs_within_5": sum(distance <= 5 for distance in distances),
                       "pairs_within_10": sum(distance <= 10 for distance in distances)})
ranked.sort(key=lambda row: (-row["pairs_within_5"], -row["pairs_within_10"],
                             row["min_dhash_distance"]))
result = {"protocol": "Five uniformly spaced decoded frames per video, 64-bit dHash; screening only, not proof of no re-encoded overlap",
          "train_videos": len(train_files), "hit_labeled_test_videos": len(test_files),
          "pairs_with_two_or_more_close_frames": sum(row["pairs_within_5"] >= 2 for row in ranked),
          "closest_for_each_test": [min((row for row in ranked if row["test"] == str(path)),
                                        key=lambda row: row["min_dhash_distance"])
                                    for path in test_files],
          "nearest_pairs": ranked[:20]}
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
