"""Audit complete ZIP local entries while the public archive is still downloading."""

import hashlib
import json
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np


ARCHIVE = Path(r"local/data/public_data/Anti-UAV410.zip")
ANNOS = Path(r"local/data/public_data/Anti-UAV410_official_repo/annos")
OUT = Path(__file__).with_name("antiuav410_partial_media_audit_2026-09-23.json")


def main():
    limit = ARCHIVE.stat().st_size
    groups = defaultdict(dict)
    entries = 0
    with ARCHIVE.open("rb") as source:
        while source.tell() + 30 <= limit:
            header = source.read(30)
            if header[:4] != b"PK\x03\x04":
                break
            _, _, flags, method, _, _, crc, compressed, size, name_len, extra_len = struct.unpack(
                "<IHHHHHIIIHH", header)
            name = source.read(name_len).decode("utf-8")
            source.seek(extra_len, 1)
            offset = source.tell()
            if flags & 8 or compressed == 0xFFFFFFFF or offset + compressed > limit:
                break
            parts = name.split("/")
            if len(parts) == 3 and parts[0] in ("train", "val", "test"):
                groups[(parts[0], parts[1])][parts[2]] = (offset, compressed, size, method, crc)
            entries += 1
            source.seek(compressed, 1)

        def read_entry(spec):
            offset, compressed, size, method, crc = spec
            source.seek(offset)
            raw = source.read(compressed)
            data = raw if method == 0 else zlib.decompress(raw, -15)
            if len(data) != size or zlib.crc32(data) != crc:
                raise ValueError(f"ZIP CRC mismatch at {offset}")
            return data

        rows = []
        for (split, seq), files in sorted(groups.items()):
            if "IR_label.json" not in files:
                continue
            label_data = read_entry(files["IR_label.json"])
            label = json.loads(label_data)
            path = ANNOS / split / f"{seq}.txt"
            if not path.exists():
                rows.append({"split": split, "sequence": seq, "annotation_missing": True})
                continue
            boxes = np.loadtxt(path, delimiter=",", ndmin=2)
            gt = np.asarray(label["gt_rect"], dtype=float)
            exist = np.asarray(label["exist"], dtype=bool)
            images = sorted(f for f in files if f.lower().endswith(".jpg"))
            expected_names = [f"{i:06d}.jpg" for i in range(1, len(boxes) + 1)]
            aligned = gt.shape == boxes.shape and len(exist) == len(boxes)
            positive = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
            box_returns = np.flatnonzero(positive[1:] & ~positive[:-1]) + 1
            exist_returns = np.flatnonzero(exist[1:] & ~exist[:-1]) + 1
            first_box = np.flatnonzero(positive)
            first_exist = np.flatnonzero(exist)
            if len(first_box):
                box_returns = box_returns[box_returns > first_box[0]]
            if len(first_exist):
                exist_returns = exist_returns[exist_returns > first_exist[0]]
            strict_joint_returns = np.asarray([i for i in box_returns if not exist[i - 1] and exist[i]], dtype=int)
            tiny = np.hypot(boxes[:, 2], boxes[:, 3]) < 10
            sample = None
            if images:
                first = images[0]
                data = read_entry(files[first])
                sample = {"file": first, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                          "jpeg_signature_ok": data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")}
            rows.append({"split": split, "sequence": seq, "frames_txt": len(boxes), "frames_jpg": len(images),
                         "frame_names_match": images == expected_names, "json_rows_match": aligned,
                         "box_mismatches": int(np.any(~np.isclose(gt, boxes, rtol=0, atol=1e-6), axis=1).sum())
                         if aligned else None,
                         "existence_mismatches": int((exist != positive).sum()) if aligned else None,
                         "exists_without_valid_box": int((exist & ~positive).sum()) if aligned else None,
                         "valid_box_but_not_exists": int((~exist & positive).sum()) if aligned else None,
                         "existence_mismatch_frame_sample": (np.flatnonzero(exist != positive)[:10] + 1).tolist()
                         if aligned else [],
                         "box_returns": len(box_returns), "exist_returns": len(exist_returns),
                         "strict_joint_returns": len(strict_joint_returns),
                         "box_tiny_returns_lt10": int(tiny[box_returns].sum()),
                         "exist_tiny_valid_returns_lt10": int((tiny[exist_returns] & positive[exist_returns]).sum()),
                         "strict_joint_tiny_returns_lt10": int(tiny[strict_joint_returns].sum()),
                         "label_sha256": hashlib.sha256(label_data).hexdigest(), "sample": sample})
    summary = {split: {"sequences": sum(r["split"] == split for r in rows),
                       "fully_aligned": sum(r["split"] == split and r.get("frame_names_match") and
                                            r.get("json_rows_match") and r.get("box_mismatches") == 0 and
                                            r.get("existence_mismatches") == 0 for r in rows),
                       "frames_jpg": sum(r.get("frames_jpg", 0) for r in rows if r["split"] == split)}
               for split in ("train", "val", "test")}
    result = {"source": "https://github.com/HwangBo94/Anti-UAV410",
              "repo_commit": "8a8eb04d976e9386b7c9c3ada5c85e5086013d52",
              "read_limit_bytes": limit, "complete_local_entries": entries, "splits": summary,
              "per_sequence": rows,
              "scope": "Only complete local ZIP entries before read_limit_bytes; archive may still be downloading."}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"read_limit_bytes": limit, "complete_local_entries": entries, "splits": summary}, indent=2))


if __name__ == "__main__":
    main()
