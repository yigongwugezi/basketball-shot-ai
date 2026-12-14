"""Pair the author's Anti-UAV410 archive with its released evaluation labels."""

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


ARCHIVE = Path(r"local/data/public_data/Anti-UAV410.zip")
ANNOS = Path(r"local/data/public_data/Anti-UAV410_official_repo/annos")
OUT = Path(__file__).with_name("antiuav410_public_media_audit_2026-09-23.json")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def filename_group(stem):
    parts = stem.split("_")
    return stem.rsplit("_", 1)[0] if len(parts) >= 4 else "_".join(parts[:2])


def main():
    frames = defaultdict(list)
    raw_labels = {}
    unusual_entries = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) == 3 and parts[0] in ("train", "val", "test"):
                if parts[2].lower().endswith(".jpg"):
                    frames[(parts[0], parts[1])].append(parts[2])
                elif parts[2] == "IR_label.json":
                    raw_labels[(parts[0], parts[1])] = name
                elif parts[2]:
                    unusual_entries.append(name)
        rows = []
        samples = []
        for split in ("train", "val", "test"):
            for path in sorted((ANNOS / split).glob("*.txt")):
                key = (split, path.stem)
                boxes = np.loadtxt(path, delimiter=",", ndmin=2)
                assert boxes.shape[1] == 4, path
                filenames = sorted(frames.get(key, []))
                label_name = raw_labels.get(key)
                label = json.loads(archive.read(label_name)) if label_name else None
                expected_names = [f"{i:06d}.jpg" for i in range(1, len(boxes) + 1)]
                names_match = filenames == expected_names
                if label:
                    gt = np.asarray(label["gt_rect"], dtype=float)
                    exist = np.asarray(label["exist"])
                    shape_match = gt.shape == boxes.shape and len(exist) == len(boxes)
                    if not shape_match:
                        raise ValueError(f"JSON/TXT row shape differs for {key}: {gt.shape}, {boxes.shape}, {len(exist)}")
                    box_mismatches = int(np.any(~np.isclose(gt, boxes, rtol=0, atol=1e-6), axis=1).sum()) if shape_match else None
                    positive = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
                    existence_mismatches = int((exist.astype(bool) != positive).sum()) if shape_match else None
                    exists_without_valid_box = int((exist.astype(bool) & ~positive).sum()) if shape_match else None
                    valid_box_but_not_exists = int((~exist.astype(bool) & positive).sum()) if shape_match else None
                    eval_skip_zero_gt = int((exist.astype(bool) & (np.sum(gt, axis=1) == 0)).sum()) if shape_match else None
                    first = np.flatnonzero(positive)
                    ret = np.flatnonzero(positive[1:] & ~positive[:-1]) + 1
                    if len(first):
                        ret = ret[ret > first[0]]
                    tiny_ret = [int(i) for i in ret if 0 < boxes[i, 2] < 16 and 0 < boxes[i, 3] < 16]
                    exist_ret = np.flatnonzero(exist.astype(bool)[1:] & ~exist.astype(bool)[:-1]) + 1
                    first_exist = np.flatnonzero(exist.astype(bool))
                    if len(first_exist):
                        exist_ret = exist_ret[exist_ret > first_exist[0]]
                    strict_joint_ret = np.asarray([i for i in ret if not exist[i - 1] and exist[i]], dtype=int)
                    official_tiny = np.hypot(boxes[:, 2], boxes[:, 3]) < 10
                    both_lt16 = (boxes[:, 2] > 0) & (boxes[:, 3] > 0) & (boxes[:, 2] < 16) & (boxes[:, 3] < 16)
                    if tiny_ret and names_match:
                        frame = tiny_ret[0] + 1
                        jpg = archive.read(f"{split}/{path.stem}/{frame:06d}.jpg")
                        samples.append({"split": split, "sequence": path.stem, "frame": frame,
                                        "box": boxes[frame - 1].tolist(), "jpg_bytes": len(jpg),
                                        "jpg_sha256": hashlib.sha256(jpg).hexdigest(),
                                        "jpg_signature_ok": jpg.startswith(b"\xff\xd8") and jpg.endswith(b"\xff\xd9")})
                else:
                    shape_match = False
                    box_mismatches = existence_mismatches = None
                    exists_without_valid_box = valid_box_but_not_exists = None
                    eval_skip_zero_gt = None
                    ret = exist_ret = strict_joint_ret = []
                    official_tiny = np.asarray([], dtype=bool)
                    both_lt16 = np.asarray([], dtype=bool)
                rows.append({"split": split, "sequence": path.stem,
                             "filename_group": filename_group(path.stem), "frames_txt": len(boxes),
                             "frames_jpg": len(filenames), "json_present": label is not None,
                             "frame_names_match": names_match, "json_shape_match": shape_match,
                             "box_mismatches": box_mismatches,
                             "existence_mismatches": existence_mismatches,
                             "exists_without_valid_box": exists_without_valid_box,
                             "valid_box_but_not_exists": valid_box_but_not_exists,
                             "official_eval_skip_exist_true_zero_gt": eval_skip_zero_gt,
                             "box_returns": len(ret), "exist_returns": len(exist_ret),
                             "strict_joint_returns": len(strict_joint_ret),
                             "box_tiny_returns_lt10": int(official_tiny[ret].sum()),
                             "exist_tiny_valid_returns_lt10": int((official_tiny[exist_ret] &
                                                                      (boxes[exist_ret, 2] > 0) &
                                                                      (boxes[exist_ret, 3] > 0)).sum()),
                             "strict_joint_tiny_returns_lt10": int(official_tiny[strict_joint_ret].sum()),
                             "strict_joint_returns_both_lt16": int(both_lt16[strict_joint_ret].sum())})
    by_split = {}
    for split in ("train", "val", "test"):
        group = [r for r in rows if r["split"] == split]
        by_split[split] = {"sequences": len(group), "frames_txt": sum(r["frames_txt"] for r in group),
                           "frames_jpg": sum(r["frames_jpg"] for r in group),
                           "fully_aligned": sum(r["frame_names_match"] and r["json_present"] and
                                                r["json_shape_match"] and r["box_mismatches"] == 0 and
                                                r["existence_mismatches"] == 0 for r in group),
                           "json_box_mismatches": sum(r["box_mismatches"] or 0 for r in group),
                           "json_existence_mismatches": sum(r["existence_mismatches"] or 0 for r in group),
                           "exists_without_valid_box": sum(r["exists_without_valid_box"] or 0 for r in group),
                           "valid_box_but_not_exists": sum(r["valid_box_but_not_exists"] or 0 for r in group),
                           "official_eval_skip_exist_true_zero_gt": sum(r["official_eval_skip_exist_true_zero_gt"] or 0 for r in group),
                           "box_returns": sum(r["box_returns"] for r in group),
                           "exist_returns": sum(r["exist_returns"] for r in group),
                           "strict_joint_returns": sum(r["strict_joint_returns"] for r in group),
                           "box_tiny_returns_lt10": sum(r["box_tiny_returns_lt10"] for r in group),
                           "exist_tiny_valid_returns_lt10": sum(r["exist_tiny_valid_returns_lt10"] for r in group),
                           "strict_joint_tiny_returns_lt10": sum(r["strict_joint_tiny_returns_lt10"] for r in group)}
        by_split[split]["strict_joint_returns_both_lt16"] = sum(r["strict_joint_returns_both_lt16"] for r in group)
        by_split[split]["videos_with_strict_joint_return_both_lt16"] = sum(r["strict_joint_returns_both_lt16"] > 0 for r in group)
    training_groups = {r["filename_group"] for r in rows if r["split"] == "train"}
    development_groups = {r["filename_group"] for r in rows if r["split"] in ("train", "val")}
    test_overlap_train = [r for r in rows if r["split"] == "test" and r["filename_group"] in training_groups]
    test_overlap_dev = [r for r in rows if r["split"] == "test" and r["filename_group"] in development_groups]
    result = {"archive_bytes": ARCHIVE.stat().st_size, "archive_sha256": sha256_file(ARCHIVE),
              "source": "https://github.com/HwangBo94/Anti-UAV410",
              "repo_commit": "8a8eb04d976e9386b7c9c3ada5c85e5086013d52",
              "splits": by_split, "unmatched_media_sequence_keys": sorted([list(k) for k in set(frames) -
                                                               {(r["split"], r["sequence"]) for r in rows}]),
              "unmatched_label_sequence_keys": sorted([list(k) for k in set(raw_labels) -
                                                               {(r["split"], r["sequence"]) for r in rows}]),
              "unusual_entry_sample": unusual_entries[:20], "sample_tiny_return_jpegs": samples,
              "test_filename_group_overlap_train": [r["sequence"] for r in test_overlap_train],
              "test_filename_group_overlap_train_or_val": [r["sequence"] for r in test_overlap_dev],
              "per_sequence": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("archive_bytes", "archive_sha256", "splits",
                                               "unmatched_media_sequence_keys", "unmatched_label_sequence_keys",
                                               "unusual_entry_sample")}, indent=2))


if __name__ == "__main__":
    main()
