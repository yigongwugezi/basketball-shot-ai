"""One frozen public train holdout for the two-sided RGB refinement."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

import cv2

from fetch_rv_dark_holdout import BASE, REVISION, ROOT, fetch
from probe_rgb_motion_refine import read, score
from probe_rgb_bidirectional_refine import refine


NAMES = ("match27_002", "match28_001", "match29_002", "match30_002", "match31_002")
MANIFEST = ROOT / "rgb_bidirectional_new_holdout_manifest.json"
OUTPUT = ROOT / "rgb_bidirectional_new_holdout.json"


def main():
    if len(sys.argv) == 2:
        import probe_balltrack_dark_decode as probe
        name = sys.argv[1]
        assert name in NAMES
        probe.NAMES = (name,)
        probe.OUTPUT = ROOT / f"{name}_dark_bidirectional_holdout.json"
        probe.main()
        return

    with urlopen(BASE + "tabletennis/info/train.json", timeout=30) as response:
        train = {tuple(item) for item in json.load(response)}
    files = []
    for name in NAMES:
        match, rally = name.split("_")
        assert (match, rally) in train
        assert int(rally) == min(int(r) for m, r in train if m == match)
        files.append(fetch(f"tabletennis/videos/{name}.mp4", ROOT / "videos" / f"{name}.mp4"))
        files.append(fetch(f"tabletennis/all/{match}/csv/{rally}_ball.csv", ROOT / "labels" / f"{name}_ball.csv"))
        print(name, "fetched", flush=True)
    MANIFEST.write_text(json.dumps({"revision": REVISION, "split": "official train.json", "names": NAMES, "files": files}, indent=2), encoding="utf-8")

    report = {"protocol": "Frozen development rule, distinct new train match prefixes; BallTrack/DARK 0.5; strict <4px primary", "clips": {}}
    for name in NAMES:
        subprocess.run([sys.executable, __file__, name], check=True)
        clip = json.loads((ROOT / f"{name}_dark_bidirectional_holdout.json").read_text(encoding="utf-8"))["clips"][name]
        cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
        assert cap.isOpened()
        rows = []
        try:
            for row in clip["details"]:
                fid = row["frame"]
                point = refine(read(cap, fid - 1), read(cap, fid), read(cap, fid + 1), row["dark"]) if row["dark"] is not None else None
                rows.append({"frame": fid, "gt": row["gt"], "dark": row["dark"], "rgb_motion": point})
        finally:
            cap.release()
        assert len(rows) == 25, (name, len(rows))
        scores = {key: score(rows, tolerance) for key, tolerance in (("strict_4px", 4), ("diagnostic_8px", 8))}
        report["clips"][name] = {"scores": scores, "baseline": clip["scores"], "details": rows}
        print(name, clip["scores"]["dark"]["strict_4px"]["f1"], scores["strict_4px"]["f1"], flush=True)
    report["macro"] = {key: {"official": mean(c["baseline"]["official"][key]["f1"] for c in report["clips"].values()),
                             "weighted": mean(c["baseline"]["weighted"][key]["f1"] for c in report["clips"].values()),
                             "dark": mean(c["baseline"]["dark"][key]["f1"] for c in report["clips"].values()),
                             "bidirectional": mean(c["scores"][key]["f1"] for c in report["clips"].values())}
                       for key in ("strict_4px", "diagnostic_8px")}
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["macro"], OUTPUT)


if __name__ == "__main__":
    main()
