"""Read-only BallTrack error audit across public train and unseen test matches."""

import json
from pathlib import Path

import cv2


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
INPUTS = {"train_dev": ("balltrack_dark_decode.json", "balltrack_dark_decode_extra.json"),
          "train_reserved": ("balltrack_dark_holdout.json",),
          "official_test": ("balltrack_dark_official_test.json",)}


def main():
    report = {}
    for split, files in INPUTS.items():
        clips = {}
        for filename in files:
            clips.update(json.loads((ROOT / filename).read_text(encoding="utf-8"))["clips"])
        rows = {}
        for name, clip in clips.items():
            cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
            assert cap.isOpened()
            width, height = int(cap.get(3)), int(cap.get(4))
            frames, fps = int(cap.get(7)), float(cap.get(5))
            cap.release()
            visible = [d for d in clip["details"] if d["gt"][0]]
            fn = [d["frame"] for d in visible if d["official"] is None]
            assert all(0 <= d["gt"][1] < width and 0 <= d["gt"][2] < height for d in visible)
            assert all(3 <= d["frame"] < frames for d in clip["details"])
            rows[name] = {"video": [width, height, frames, fps], "labels": len(clip["details"]),
                          "visible": len(visible), "false_negative_frames": fn,
                          "strict_4px_counts": clip["scores"]["official"]["strict_4px"]["counts"]}
        report[split] = {"clips": rows, "total_visible": sum(x["visible"] for x in rows.values()),
                         "total_false_negative": sum(len(x["false_negative_frames"]) for x in rows.values())}
    output = ROOT / "balltrack_dark_split_shift_audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({split: (item["total_visible"], item["total_false_negative"]) for split, item in report.items()})
    print(output)


if __name__ == "__main__":
    main()
