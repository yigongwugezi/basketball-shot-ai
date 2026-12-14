"""Render raw-video frame contact sheets around frozen shot outcome markers."""

import json
from pathlib import Path

import cv2


MANIFEST = Path(__file__).with_name("TRACKID3X3_OUTDOOR_INPUT_MANIFEST_2026-09-21.json")
VIDEO_ROOT = Path(r"local/data/public_data/trackid3x3_video/Outdoor")
OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/trackid3x3_shot_review"
GAMES = {"IMG_0105", "IMG_0115"}
SHOT_TYPES = {"FG success", "FG failure", "FT success"}


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for game in manifest["games"]:
        if game["game"] not in GAMES:
            continue
        path = VIDEO_ROOT / f"{game['game']}.MOV"
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"video unavailable: {path}")
        for event in game["events"]:
            if event["type"] not in SHOT_TYPES:
                continue
            marker = event["frame"]
            # The source split_mov.py converts delimitation CSV labels from
            # one-based frame numbers to zero-based decoded video indices.
            marker_video = marker - 1
            selected = set(range(max(0, marker_video - 180), marker_video + 31, 10))
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(selected))
            thumbnails = []
            for frame in range(min(selected), max(selected) + 1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"cannot decode {game['game']} frame {frame}")
                if frame not in selected:
                    continue
                tile = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, 0), (250, 38), (0, 0, 0), -1)
                cv2.putText(tile, f"video {frame}  d{frame-marker_video:+}", (8, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
                thumbnails.append(tile)
            import numpy as np
            while len(thumbnails) % 4:
                thumbnails.append(np.zeros_like(thumbnails[0]))
            sheet = np.vstack([np.hstack(thumbnails[i:i + 4]) for i in range(0, len(thumbnails), 4)])
            target = OUTPUT / f"{game['game']}_CSVmarker{marker}_corrected_{event['type'].replace(' ', '_')}.jpg"
            cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(target)
        cap.release()


if __name__ == "__main__":
    main()
