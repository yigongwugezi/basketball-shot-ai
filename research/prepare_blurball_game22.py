"""Stage public BlurBall game 22 for the authors' frame-directory evaluator."""

from pathlib import Path
import sys
from zipfile import ZipFile

import cv2


game = sys.argv[1] if len(sys.argv) > 1 else "22"
assert game in {"22", "23", "24", "25"}
source = Path(r"local/research/BLURBALL_AUDIT_20261004")
root = Path(r"local/workspace/research_tmp") / f"BLURBALL_GAME{game}" / "matches" / game
videos = ((source / "test_game22" / "video") if game == "22" else
          Path(r"local/data/public_data/downloads/blurball_public_audit_20260928/test_videos") / game)
(root / "csv").mkdir(parents=True, exist_ok=True)

with ZipFile(source / "all_csv_endpoint_annotations.zip") as archive:
    for video in sorted(videos.glob("*.mp4")):
        clip = video.stem
        csv_bytes = archive.read(
            f"all_csv_endpoint_annotations/{game}_endpoint_csv_{clip}.csv"
        )
        (root / "csv" / f"{clip}.csv").write_bytes(csv_bytes)
        expected = len(csv_bytes.splitlines()) - 1
        frame_dir = root / "frames" / clip
        frame_dir.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(video))
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            target = frame_dir / f"{count:05d}.png"
            if not target.is_file() and not cv2.imwrite(str(target), frame):
                raise OSError(target)
            count += 1
        capture.release()
        assert count == expected, (clip, count, expected)
        assert len(list(frame_dir.glob("*.png"))) == expected, clip
        print(f"{clip}: {count} frames, CSV aligned", flush=True)
