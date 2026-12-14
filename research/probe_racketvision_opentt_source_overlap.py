"""Collect one published RacketVision table-tennis clip per match for scene-overlap QA."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import requests


HERE = Path(__file__).parent
REVISION = "85157ca21faa2abca96d837dd2b963738029bcc8"
ROOT = Path(r"local/data/public_data/downloads/racketvision_overlap_probe")
INVENTORY = json.loads((HERE / "racketvision_video_inventory_2026-09-21.json").read_text())["videos"]


def fetch(item):
    match, entry = item
    dest = ROOT / f"{match}.mp4"
    if not dest.exists() or dest.stat().st_size != entry["bytes"]:
        url = ("https://huggingface.co/datasets/linfeng302/RacketVision/resolve/"
               + REVISION + "/" + entry["path"] + "?download=true")
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        if len(response.content) != entry["bytes"]:
            raise ValueError(f"size mismatch: {match}")
        dest.write_bytes(response.content)
    capture = cv2.VideoCapture(str(dest))
    capture.set(cv2.CAP_PROP_POS_FRAMES, min(30, entry["metadata_frames"] - 1))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"unreadable clip: {match}")
    thumb = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    cv2.putText(thumb, match + " / " + entry["official_split"], (4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return match, {"path": entry["path"], "official_split": entry["official_split"],
                   "bytes": entry["bytes"], "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}, thumb


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    representatives = {}
    for key, entry in INVENTORY.items():
        sport, match, rally = key.split("/")
        if sport == "tabletennis" and (match not in representatives or rally < representatives[match][0]):
            representatives[match] = (rally, entry)
    items = sorted(((match, value[1]) for match, value in representatives.items()),
                   key=lambda item: int(item[0].removeprefix("match")))
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(fetch, items))
    sheet = cv2.vconcat([cv2.hconcat([row[2] for row in results[i:i + 5]])
                         for i in range(0, len(results), 5)])
    image = HERE.parent / "artifacts/racketvision_opentt_50_match_scene_probe.jpg"
    cv2.imwrite(str(image), sheet)
    report = {"revision": REVISION, "probe": "lowest rally ID and frame 30 (or last) per match",
              "source_matches": len(results), "contact_sheet": str(image),
              "representatives": {match: metadata for match, metadata, _ in results}}
    output = HERE / "RACKETVISION_OPENTT_SOURCE_OVERLAP_PROBE_2026-09-21.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("sources", len(results), "contact_sheet", image, flush=True)


if __name__ == "__main__":
    main()
