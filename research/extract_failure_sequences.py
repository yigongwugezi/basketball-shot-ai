"""Save raw frames around CLEAN25 case 6/7 release and late candidates."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/FROZEN_CLEAN25.json")
FRAME_IDS = {
    "CLEAN25_PROVISIONAL_06": (30, 36, 47, 50, 65, 80, 90, 97, 102, 111),
    "CLEAN25_PROVISIONAL_07": (27, 30, 39, 50, 59, 70, 85, 98, 100, 106),
}
OUT = ROOT / "research" / "failure_sequences"


def extract():
    cases = {x["clean_case_id"]: x for x in json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]}
    OUT.mkdir(exist_ok=True)
    for name, wanted in FRAME_IDS.items():
        capture = cv2.VideoCapture(cases[name]["candidate_clip_path"])
        images = {}
        try:
            for frame_id in range(max(wanted) + 1):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Read failed {name} f{frame_id}")
                if frame_id in wanted:
                    images[frame_id] = frame
        finally:
            capture.release()
        tiles = []
        for frame_id in wanted:
            image = cv2.resize(images[frame_id], (510, 287))
            tile = np.full((315, 510, 3), 245, dtype=np.uint8)
            tile[28:] = image
            cv2.putText(tile, f"{name[-2:]} f{frame_id:03}", (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)
            tiles.append(tile)
            cv2.imwrite(str(OUT / f"{name[-2:]}_f{frame_id:03}.png"), images[frame_id])
        blank = np.full_like(tiles[0], 245)
        tiles.extend([blank] * ((3 - len(tiles) % 3) % 3))
        cv2.imwrite(str(OUT / f"{name[-2:]}_sequence.png"), cv2.vconcat([
            cv2.hconcat(tiles[i:i + 3]) for i in range(0, len(tiles), 3)
        ]))


if __name__ == "__main__":
    extract()
