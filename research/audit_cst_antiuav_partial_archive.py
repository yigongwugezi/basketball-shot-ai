"""Read complete local ZIP entries in CST's first public split volume."""

import hashlib
import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np


VOLUME = Path(r"local/data/public_data/CST-AntiUAV/CST-AntiUAV.z01")
ANNOTATIONS = Path(r"local/data/public_data/official_baselines/CST-Anti-UAV/annos")
OUTPUT = Path(__file__).with_name("cst_antiuav_partial_media_alignment_2026-09-23.json")
PREFIX = "CST-AntiUAV/CST-AntiUAV/"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    entries = {}
    boundary_frames = {}
    with VOLUME.open("rb") as src:
        assert src.read(4) == b"PK\x07\x08"
        while True:
            header = src.read(30)
            if len(header) < 30 or header[:4] != b"PK\x03\x04":
                break
            _, _, flags, method, _, _, crc, compressed, size, name_len, extra_len = struct.unpack(
                "<IHHHHHIIIHH", header
            )
            name = src.read(name_len).decode("utf-8")
            src.seek(extra_len, 1)
            offset = src.tell()
            if flags & 8 or compressed == 0xFFFFFFFF or offset + compressed > VOLUME.stat().st_size:
                break
            entries[name] = (offset, compressed, size, method, crc)
            src.seek(compressed, 1)

        def read_entry(name):
            offset, compressed, size, method, crc = entries[name]
            src.seek(offset)
            raw = src.read(compressed)
            data = raw if method == 0 else zlib.decompress(raw, -15)
            assert len(data) == size and zlib.crc32(data) == crc
            return data

        grouped = {}
        for name in entries:
            if not name.startswith(PREFIX):
                continue
            parts = name[len(PREFIX) :].split("/")
            if len(parts) == 3 and parts[0] in ("train", "val", "test"):
                grouped.setdefault((parts[0], parts[1]), {})[parts[2]] = name

        sequences = []
        for (split, seq), files in sorted(grouped.items()):
            if "IR_label.json" not in files:
                continue
            label_bytes = read_entry(files["IR_label.json"])
            label = json.loads(label_bytes)
            gt = label["gt"]
            ann_path = ANNOTATIONS / split / f"{seq}.txt"
            ann = [list(map(float, row.split(","))) for row in ann_path.read_text().splitlines()]
            images = sorted(f for f in files if f.endswith(".jpg"))
            equal = len(gt) == len(ann) and all(
                len(a) == len(b) and all(abs(float(x) - float(y)) < 1e-6 for x, y in zip(a, b))
                for a, b in zip(gt, ann)
            )
            exist = label["exist"]
            presence_agrees = len(exist) == len(gt) and all(
                bool(flag) == any(float(value) != 0 for value in box)
                for flag, box in zip(exist, gt)
            )
            returns = []
            seen = False
            for t, flag in enumerate(exist):
                if flag and t and not exist[t - 1] and seen:
                    start = t - 1
                    while start and not exist[start - 1]:
                        start -= 1
                    returns.append({"frame_index": t, "gap": t - start,
                                    "gap_has_occlusion": any(label["OC"][start:t]),
                                    "gap_has_out_of_view": any(label["OV"][start:t])})
                seen |= bool(flag)
            sample = {}
            if len(images) == len(gt):
                if len(images) >= 2:
                    boundary_frames[(split, seq)] = [
                        read_entry(files[images[i]]) for i in (0, 1, -2, -1)
                    ]
                for index in sorted(set((0, len(images) // 2, len(images) - 1))):
                    frame = read_entry(files[images[index]])
                    sample[str(index)] = {"name": images[index], "bytes": len(frame), "sha256": sha256(frame)}
                if seq == "building_68" and returns:
                    index = returns[0]["frame_index"]
                    frame = read_entry(files[images[index]])
                    preview = VOLUME.parent / "audit_extract" / "building_68_first_return.jpg"
                    preview.parent.mkdir(exist_ok=True)
                    preview.write_bytes(frame)
            sequences.append(
                {"split": split, "sequence": seq, "frames": len(images), "gt_rows": len(gt),
                 "repo_rows": len(ann), "boxes_equal": equal, "label_sha256": sha256(label_bytes),
                 "presence_agrees_with_boxes": presence_agrees,
                 "present_frames": sum(bool(flag) for flag in exist),
                 "occlusion_frames": sum(bool(flag) for flag in label["OC"]),
                 "out_of_view_frames": sum(bool(flag) for flag in label["OV"]),
                 "return_events": returns,
                 "label_keys": sorted(label), "sample_images": sample}
            )

    digest = hashlib.sha256()
    with VOLUME.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(block)
    def frame_diff(a, b):
        im_a = cv2.imdecode(np.frombuffer(a, np.uint8), cv2.IMREAD_GRAYSCALE)
        im_b = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
        if im_a.shape != im_b.shape:
            return None
        return round(float(np.mean(cv2.absdiff(im_a, im_b))), 3)

    boundaries = []
    for (split, seq), frames in sorted(boundary_frames.items()):
        stem, _, number = seq.rpartition("_")
        if not number.isdigit():
            continue
        following = boundary_frames.get((split, f"{stem}_{int(number) + 1}"))
        if following:
            boundaries.append({"from": seq, "to": f"{stem}_{int(number) + 1}",
                               "cross_boundary_mae": frame_diff(frames[-1], following[0]),
                               "within_before_mae": frame_diff(frames[-2], frames[-1]),
                               "within_after_mae": frame_diff(following[0], following[1])})

    result = {
        "source_volume": str(VOLUME), "volume_sha256": digest.hexdigest(),
        "complete_local_entries_in_z01": len(entries), "sequences_with_complete_label_in_z01": sequences,
        "adjacent_number_boundary_checks": boundaries,
        "scope": "Only entries fully contained in z01; later volumes not validated.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({"entries": len(entries), "sequences": len(sequences),
                      "all_aligned": all(s["boxes_equal"] and s["presence_agrees_with_boxes"]
                                         and s["frames"] == s["gt_rows"] for s in sequences),
                      "output": str(OUTPUT)}))


if __name__ == "__main__":
    main()
