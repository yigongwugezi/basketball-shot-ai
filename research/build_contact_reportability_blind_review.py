"""Build small, label-blind contact sheets for the 32-item protocol dry run."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ITEMS = HERE / "contact_reportability_items_v0_1.csv"
OUT = Path(r"local/experiments/contact_reportability_pilot_v0_1")
FORBIDDEN = {"visibility", "ball_x", "ball_y", "x", "y"}


def main():
    with ITEMS.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert not (set(reader.fieldnames or ()) & FORBIDDEN), "blind manifest leaks labels"
        rows = list(reader)
    assert len(rows) == 32 and len({row["item_id"] for row in rows}) == 32

    groups = defaultdict(list)
    for row in rows:
        video = Path(row["video_path"])
        assert video.is_file()
        assert hashlib.sha256(video.read_bytes()).hexdigest().upper() == row["video_sha256"].upper()
        groups[row["source_group"]].append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for group, items in sorted(groups.items()):
        item_strips = []
        for row in items:
            cap = cv2.VideoCapture(row["video_path"])
            tiles = []
            nominal = int(row["nominal_event_frame"])
            available_start = int(row["window_start_frame"])
            available_end = int(row["window_end_frame"])
            for frame_number in range(nominal - 4, nominal + 5):
                header = np.zeros((28, 480, 3), dtype=np.uint8)
                text = f"{row['item_id']}  frame {frame_number}"
                cv2.putText(header, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                if frame_number < available_start or frame_number > available_end:
                    frame = np.zeros((270, 480, 3), dtype=np.uint8)
                    cv2.putText(frame, "OUTSIDE VIDEO", (132, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)
                    tiles.append(np.concatenate((header, frame), axis=0))
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = cap.read()
                assert ok, f"cannot decode {row['item_id']} frame {frame_number}"
                frame = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
                tiles.append(np.concatenate((header, frame), axis=0))
            cap.release()
            item_strips.append(np.concatenate(tiles, axis=1))
        output = OUT / f"{group.replace('/', '_').replace(chr(92), '_')}.jpg"
        assert cv2.imwrite(str(output), np.concatenate(item_strips, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 95])
        outputs.append(output)

    total = sum(path.stat().st_size for path in outputs)
    print(f"items={len(rows)} groups={len(groups)} sheets={len(outputs)} bytes={total}")


if __name__ == "__main__":
    main()

