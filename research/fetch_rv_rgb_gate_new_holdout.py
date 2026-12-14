"""Fetch five previously unopened RacketVision public train match prefixes."""

import json
from urllib.request import urlopen

import fetch_rv_dark_holdout as base


NAMES = ("match22_002", "match23_002", "match24_002", "match25_001", "match26_002")
OUTPUT = base.ROOT / "rgb_motion_quality_gate_new_holdout_manifest.json"


def main():
    with urlopen(base.BASE + "tabletennis/info/train.json", timeout=30) as source:
        train = {tuple(item) for item in json.load(source)}
    files = []
    for name in NAMES:
        match, rally = name.split("_")
        assert (match, rally) in train
        files.append(base.fetch(f"tabletennis/videos/{name}.mp4", base.ROOT / "videos" / f"{name}.mp4"))
        files.append(base.fetch(f"tabletennis/all/{match}/csv/{rally}_ball.csv", base.ROOT / "labels" / f"{name}_ball.csv"))
        print(name, "fetched", flush=True)
    OUTPUT.write_text(json.dumps({"revision": base.REVISION, "split": "official tabletennis train.json", "names": NAMES, "files": files}, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
