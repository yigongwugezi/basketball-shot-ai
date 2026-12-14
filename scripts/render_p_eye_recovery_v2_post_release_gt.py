"""Render post-release candidate sheets for manual burned-set GT only."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
OUT = DATA / "P_EYE_RECOVERY_V2" / "post_release_gt_sheets"
CASES = (5, 7, 8, 11, 13, 14, 15, 16)


def load(path): return json.loads(path.read_text(encoding="utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    human_release = {
        index + 1: row["human_release_reference_frame"]
        for index, row in enumerate(load(DATA / "HUMAN_RELEASE_GT_V1.json")["labels"])
    }
    for case in CASES:
        directory = FIRST / f"CASE_{case:02d}"
        x1, x2 = load(directory / "FIRST_PASS_X1.json"), load(directory / "FIRST_PASS_X2_X2_2.json")
        release = human_release[case]
        diagnostics = {int(item["frame_index"]): item.get("candidates") or [] for item in x1.get("diagnostics") or []}
        selected = {int(item["frame_index"]): item.get("observation_id") for item in x1.get("track") or []}
        tiles = []
        for frame in range(int(release), int(release) + 6):
            image = cv2.imread(str(directory / "frames" / f"frame_{frame:06d}.jpg"))
            if image is None: continue
            for index, candidate in enumerate(diagnostics.get(frame, [])):
                xy = tuple(np.round([candidate["center_x_px"], candidate["center_y_px"]]).astype(int))
                color = (0, 255, 255) if candidate["observation_id"] == selected.get(frame) else (255, 255, 0)
                cv2.circle(image, xy, max(4, int(candidate.get("short_side_px") or 8) // 2), color, 2)
                cv2.putText(image, f"{index}:{candidate['observation_id']}", (xy[0] + 4, xy[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
            cv2.putText(image, f"CASE {case:02d} frame {frame} (release {release})", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(image, (640, 360)))
        while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
        sheet = cv2.vconcat([cv2.hconcat(tiles[index:index + 3]) for index in range(0, len(tiles), 3)])
        cv2.imwrite(str(OUT / f"CASE_{case:02d}_release_to_plus5.jpg"), sheet)
        crop_tiles = []
        for frame in range(int(release), int(release) + 6):
            image = cv2.imread(str(directory / "frames" / f"frame_{frame:06d}.jpg"))
            for candidate in diagnostics.get(frame, []):
                radius = max(20, int((candidate.get("short_side_px") or 8) * 5))
                x, y = int(candidate["center_x_px"]), int(candidate["center_y_px"])
                crop = image[max(0, y - radius):min(image.shape[0], y + radius), max(0, x - radius):min(image.shape[1], x + radius)]
                crop = cv2.resize(crop, (128, 128))
                cv2.putText(crop, candidate["observation_id"], (3, 16), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 255), 1, cv2.LINE_AA)
                crop_tiles.append(crop)
        while len(crop_tiles) % 8: crop_tiles.append(np.zeros_like(crop_tiles[0]))
        crop_sheet = cv2.vconcat([cv2.hconcat(crop_tiles[index:index + 8]) for index in range(0, len(crop_tiles), 8)])
        cv2.imwrite(str(OUT / f"CASE_{case:02d}_candidate_crops_release_to_plus5.jpg"), crop_sheet)


if __name__ == "__main__": main()
