"""Render raw-frame and crop evidence for each current product candidate."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "research" / "clean25_failure_candidate_snapshot_2026-09-21.json"
MANIFEST = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/FROZEN_CLEAN25.json")
OUT = ROOT / "research" / "candidate_audit_sheets"


def render_tile(image, label, box):
    tile = np.full((460, 510, 3), 245, dtype=np.uint8)
    marked = image.copy()
    x1, y1, x2, y2 = map(round, box)
    cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 0, 255), 3)
    tile[28:315, :] = cv2.resize(marked, (510, 287))
    cx, cy = round((x1 + x2) / 2), round((y1 + y2) / 2)
    crop = image[max(0, cy - 32):cy + 32, max(0, cx - 32):cx + 32]
    crop = cv2.resize(crop, (132, 132), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(crop, (52, 52), (80, 80), (0, 0, 255), 1)
    tile[320:452, 5:137] = crop
    cv2.putText(tile, label, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 1)
    cv2.putText(tile, f"center=({cx},{cy})", (155, 366), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1)
    return tile


def render():
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    paths = {x["clean_case_id"]: Path(x["candidate_clip_path"]) for x in manifest["cases"]}
    OUT.mkdir(exist_ok=True)
    for case_id, case in snapshot.items():
        capture = cv2.VideoCapture(str(paths[case_id]))
        wanted = {row["frame"] for row in case["frames"]}
        images = {}
        try:
            for i in range(max(wanted) + 1):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read {case_id} frame {i}")
                if i in wanted:
                    images[i] = frame
        finally:
            capture.release()
        tiles = []
        for row in case["frames"]:
            for kind in ("specialist", "general"):
                for index, item in enumerate(row[kind]):
                    label = f"{case_id[-2:]} f{row['frame']:03} {kind[0]}{index} {item['confidence']:.3f}"
                    tiles.append(render_tile(images[row["frame"]], label, item["bbox"]))
        blank = np.full_like(tiles[0], 245)
        tiles.extend([blank] * ((3 - len(tiles) % 3) % 3))
        sheet = cv2.vconcat([cv2.hconcat(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(str(OUT / f"{case_id[-2:]}_candidates.png"), sheet)
        print(case_id, len(tiles), sheet.shape[:2])


if __name__ == "__main__":
    render()
