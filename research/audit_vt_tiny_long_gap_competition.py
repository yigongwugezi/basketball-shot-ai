"""GT-only capacity audit: ambiguity after long RGB/IR paired-label gaps."""

import collections
import json
import math
import statistics
import zipfile
from pathlib import Path

from audit_vt_tiny_mot_strict_witness import ARCHIVE, center, labels

OUT = Path(__file__).with_name("vt_tiny_long_gap_competition_2026-09-23.json")


def run(split, archive):
    rgb, ir = labels(archive, split, "00"), labels(archive, split, "01")
    paired = collections.defaultdict(list)
    rgb_by_frame = collections.defaultdict(list)
    for (video, frame, track), box in rgb.items():
        if max(box[2:]) < 16 and min(box[2:]) > 0:
            rgb_by_frame[video, frame].append((track, center(box)))
        other = ir.get((video, frame, track))
        if other and min(box[2:]+other[2:]) > 0 and max(box[2:]+other[2:]) < 16:
            x, y = center(box)
            u, v = center(other)
            paired[video].append((frame, track, (x, y), (u, v), (u-x, v-y)))

    events = []
    for video, rows in paired.items():
        frames = sorted({row[0] for row in rows})
        cutoff = frames[int(len(frames)*.25)] if len(frames) > 3 else frames[0]
        fit = [row for row in rows if row[0] < cutoff]
        if len(fit) < 10:
            continue
        shift = tuple(statistics.median(row[4][axis] for row in fit) for axis in (0, 1))
        last = {}
        for frame, track, xy, uv, delta in sorted(rows):
            prior = last.get(track)
            last[track] = (frame, delta)
            if frame < cutoff or prior is None or frame-prior[0] <= 20:
                continue
            # Apply video calibration to IR target to predict its RGB center.
            predicted = (uv[0]-shift[0], uv[1]-shift[1])
            true_dist = math.dist(predicted, xy)
            competitors = [math.dist(predicted, pos) for tid, pos in rgb_by_frame[video, frame]
                           if tid != track]
            nearest = min(competitors, default=float("inf"))
            prior_predicted = (uv[0]-prior[1][0], uv[1]-prior[1][1])
            prior_true_dist = math.dist(prior_predicted, xy)
            prior_nearest = min((math.dist(prior_predicted, pos)
                                 for tid, pos in rgb_by_frame[video, frame] if tid != track),
                                default=float("inf"))
            rgb_gap_covered = sum((video, f, track) in rgb
                                  for f in range(prior[0]+1, frame))
            rgb_immediately_before = (video, frame-1, track) in rgb
            events.append({"video": video, "stem": video.rsplit("_", 1)[0],
                           "frame": frame, "track": track, "gap": frame-prior[0]-1,
                           "rgb_gap_covered": rgb_gap_covered,
                           "rgb_gap_fraction": rgb_gap_covered/(frame-prior[0]-1),
                           "rgb_immediately_before": rgb_immediately_before,
                           "true_distance": true_dist,
                           "nearest_competitor": nearest,
                           "competitor_closer_than_true": nearest < true_dist,
                           "prior_gt_competitor_closer_than_true": prior_nearest < prior_true_dist,
                           "competitor_within_8": nearest <= 8,
                           "competitor_within_16": nearest <= 16,
                           "competitor_within_32": nearest <= 32})
    summary = {"events": len(events), "videos": len({e["video"] for e in events}),
               "stems": len({e["stem"] for e in events})}
    summary["rgb_immediately_before"] = sum(e["rgb_immediately_before"] for e in events)
    summary["rgb_full_gap_covered"] = sum(e["rgb_gap_fraction"] == 1 for e in events)
    summary["rgb_no_gap_labels"] = sum(e["rgb_gap_covered"] == 0 for e in events)
    for field in ("competitor_closer_than_true", "prior_gt_competitor_closer_than_true",
                  "competitor_within_8",
                  "competitor_within_16", "competitor_within_32"):
        summary[field] = sum(e[field] for e in events)
        by_video = collections.defaultdict(list)
        for event in events:
            by_video[event["video"]].append(event[field])
        summary[field+"_video_macro"] = (statistics.mean(sum(v)/len(v) for v in by_video.values())
                                             if by_video else None)
    summary["fixed_wrong_prior_gt_right"] = sum(
        e["competitor_closer_than_true"] and not e["prior_gt_competitor_closer_than_true"]
        for e in events)
    summary["fixed_right_prior_gt_wrong"] = sum(
        not e["competitor_closer_than_true"] and e["prior_gt_competitor_closer_than_true"]
        for e in events)
    return {"summary": summary, "events": events}


if __name__ == "__main__":
    with zipfile.ZipFile(ARCHIVE) as archive:
        result = {"definition": "GT-only: paired RGB/IR max side <16; first 25% frames fit per-video"
                  " median IR-minus-RGB shift; score later paired return after >20-frame same-ID"
                  " paired-label gap; competitors are other RGB GT tiny boxes in same frame.",
                  "train": run("train", archive), "test": run("test", archive)}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k]["summary"] for k in ("train", "test")}, indent=2))
