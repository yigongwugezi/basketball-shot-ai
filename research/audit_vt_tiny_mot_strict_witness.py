"""Count strict tiny-target cross-modal label gaps; descriptive data audit only."""

import collections
import json
import math
import zipfile
from pathlib import Path

ARCHIVE = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
OUT = Path(__file__).with_name("vt_tiny_mot_strict_witness_audit_2026-09-23.json")


def labels(archive, split, modality):
    doc = json.loads(archive.read(
        f"VT-Tiny-MOT/annotations/instances_{modality}_{split}2017.json"))
    images = {item["id"]: (item["file_name"].split("/")[0], item["mot_frame_id"])
              for item in doc["images"]}
    result = {}
    for item in doc["annotations"]:
        video, frame = images[item["image_id"]]
        key = (video, frame, item["track_id"])
        result.setdefault(key, item["bbox"])
    return result


def center(box):
    return (box[0]+box[2]/2, box[1]+box[3]/2)


def tiny(box):
    return 0 < box[2] < 16 and 0 < box[3] < 16


def audit():
    output = {"definition": "IR same-track gap >=5 frames, RGB track annotated in every gap frame,"
               " both modalities present and tiny at both endpoints, endpoint center offset <=8px and"
               " endpoint offset change <=4px; descriptive label audit, not validated occlusion"}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for split in ("train", "test"):
            rgb, ir = labels(archive, split, "00"), labels(archive, split, "01")
            grouped = collections.defaultdict(list)
            for video, frame, tid in ir:
                grouped[(video, tid)].append(frame)
            selected = []
            all_gap5 = 0
            witness_all = 0
            for (video, tid), frames in grouped.items():
                for a, b in zip(sorted(frames), sorted(frames)[1:]):
                    if b-a-1 < 5:
                        continue
                    all_gap5 += 1
                    if not all((video, f, tid) in rgb for f in range(a+1, b)):
                        continue
                    witness_all += 1
                    endpoints = [(ir[video, f, tid], rgb.get((video, f, tid))) for f in (a, b)]
                    if any(other is None or not tiny(first) or not tiny(other)
                           for first, other in endpoints):
                        continue
                    offsets = [(center(other)[0]-center(first)[0],
                                center(other)[1]-center(first)[1])
                               for first, other in endpoints]
                    if max(math.hypot(*offset) for offset in offsets) > 8:
                        continue
                    if math.dist(*offsets) > 4:
                        continue
                    selected.append({"video": video, "track_id": tid,
                                     "last_ir_frame": a, "next_ir_frame": b,
                                     "gap_frames": b-a-1})
            output[split] = {"all_ir_gaps_ge5": all_gap5,
                             "full_rgb_witness_gaps_ge5": witness_all,
                             "strict_tiny_witness_gaps": len(selected),
                             "strict_videos": len({x["video"] for x in selected}),
                             "strict_stems": len({x["video"].rsplit("_",1)[0] for x in selected}),
                             "examples": selected[:20]}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({s: {k:v for k,v in d.items() if k!="examples"}
                      for s,d in output.items() if isinstance(d,dict)}, indent=2))


if __name__ == "__main__":
    audit()
