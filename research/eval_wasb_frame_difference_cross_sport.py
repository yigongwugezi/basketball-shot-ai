"""Run the frozen frame-difference centroid on public tennis and soccer sources."""

import json
import sys
from pathlib import Path

from eval_wasb_frame_difference_centroid import frames_from_paths, process_clip, score


DATA = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets")
EXPERIMENT = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
OUTPUT = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
target = sys.argv[1]
if target == "tennis_game8":
    rows = json.loads((EXPERIMENT / "tennis_full_step3/heatmap_probe_thr03_with_predictions.json").read_text())
    clips = sorted((DATA / "tennis/game8").iterdir())
    clips = [clip for clip in clips if clip.is_dir()]
    assert clips
    groups = []
    for clip in clips:
        files = sorted(clip.glob("*.jpg"))
        n = len(files) // 3 * 3
        groups.append((files[:n], n))
elif target == "soccer_ID-5":
    rows = json.loads((EXPERIMENT / "soccer_full_thr05_predictions.json").read_text())
    files = sorted((DATA / "soccer/frames/ID-5").glob("*.png"))
    n = len(files) // 3 * 3
    groups = [(files[:n], n)]
else:
    raise ValueError(target)

original, refined = [], []
start = 0
for files, n in groups:
    pairs = process_clip(rows[start:start + n], frames_from_paths(files))
    original.extend(pairs[0])
    refined.extend(pairs[2])
    start += n
assert start == sum(n for _, n in groups)
result = {"source": target, "frames": start,
          "protocol": "Fixed no-label three-frame absolute-difference top-quartile centroid from eval_wasb_frame_difference_centroid.py, original-image <4px; predeclared cross-sport exploratory test, no tuning.",
          "direct": score(original), "refined": score(refined)}
out = OUTPUT / f"frame_difference_centroid_{target}.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(out, result, flush=True)
