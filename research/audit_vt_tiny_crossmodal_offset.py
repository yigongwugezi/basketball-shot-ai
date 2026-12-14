"""GT-only diagnostic of paired tiny RGB/IR center offsets; never a deployable aligner."""

import collections
import json
import math
import statistics
import zipfile
from pathlib import Path

from audit_vt_tiny_mot_strict_witness import ARCHIVE, center, labels

OUT = Path(__file__).with_name("vt_tiny_crossmodal_offset_2026-09-23.json")


def fraction_over(values, threshold=8):
    return sum(value > threshold for value in values) / len(values)


result = {"definition": "GT paired same-frame same-ID boxes; max side <16px; first 25%"
          " unique frames fit constant center offset; later 75% score; diagnostic only"}
with zipfile.ZipFile(ARCHIVE) as archive:
    for split in ("train", "test"):
        rgb, ir = labels(archive, split, "00"), labels(archive, split, "01")
        grouped = collections.defaultdict(list)
        for (video, frame, track), box in rgb.items():
            other = ir.get((video, frame, track))
            if other is None or max(box[2], box[3], other[2], other[3]) >= 16:
                continue
            cx, cy = center(box)
            ix, iy = center(other)
            grouped[video].append((frame, track, ix - cx, iy - cy))
        all_pairs = [math.hypot(dx, dy) for rows in grouped.values()
                     for _, _, dx, dy in rows]
        hold_raw, hold_video, seen_raw, seen_video, seen_track = [], [], [], [], []
        macro = []
        for video, rows in grouped.items():
            frames = sorted({frame for frame, *_ in rows})
            cutoff = frames[int(len(frames) * .25)] if len(frames) > 3 else frames[0]
            fit = [row for row in rows if row[0] < cutoff]
            hold = [row for row in rows if row[0] >= cutoff]
            if len(fit) < 10 or not hold:
                continue
            vx = statistics.median(row[2] for row in fit)
            vy = statistics.median(row[3] for row in fit)
            by_track = collections.defaultdict(list)
            for row in fit:
                by_track[row[1]].append(row)
            track_shift = {track: (statistics.median(row[2] for row in track_rows),
                                   statistics.median(row[3] for row in track_rows))
                           for track, track_rows in by_track.items()
                           if len(track_rows) >= 3}
            video_raw, video_corrected = [], []
            for _, track, dx, dy in hold:
                raw, corrected = math.hypot(dx, dy), math.hypot(dx - vx, dy - vy)
                hold_raw.append(raw)
                hold_video.append(corrected)
                video_raw.append(raw)
                video_corrected.append(corrected)
                if track in track_shift:
                    tx, ty = track_shift[track]
                    seen_raw.append(raw)
                    seen_video.append(corrected)
                    seen_track.append(math.hypot(dx - tx, dy - ty))
            macro.append((fraction_over(video_raw), fraction_over(video_corrected)))
        result[split] = {
            "tiny_same_id_pairs": len(all_pairs),
            "tiny_raw_gt8_rate": fraction_over(all_pairs),
            "eligible_videos": len(macro),
            "heldout_pairs": len(hold_raw),
            "heldout_raw_gt8_rate": fraction_over(hold_raw),
            "heldout_video_shift_gt8_rate": fraction_over(hold_video),
            "video_macro_raw_gt8_rate": statistics.mean(pair[0] for pair in macro),
            "video_macro_shift_gt8_rate": statistics.mean(pair[1] for pair in macro),
            "seen_track_heldout_pairs": len(seen_raw),
            "seen_track_raw_gt8_rate": fraction_over(seen_raw),
            "seen_track_video_shift_gt8_rate": fraction_over(seen_video),
            "seen_track_track_shift_gt8_rate": fraction_over(seen_track),
        }
OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
