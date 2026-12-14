"""Fully extract and decode fixed frames of the 29.97-fps public video."""

import hashlib
import json
import shutil
import zipfile
import zlib
from pathlib import Path

import cv2

from inspect_vnl_zip import RangeReader

ROOT = Path(__file__).parent
DATA = Path("local/data/public_data/downloads/fine_badminton_public_audit_20260927")
URL = "https://zenodo.org/api/records/20292976/files/Fine-Badminton.zip/content"
MARKER = "Lee Chong Wei vs Kento Momota - 2018 Badminton Asian Championship Semi Final.mp4"
out = DATA / "fine_badminton_2018_29_97_complete.mp4"
with zipfile.ZipFile(RangeReader(URL)) as archive:
    member = next(info for info in archive.infolist() if info.filename.endswith(MARKER))
    if not out.exists() or out.stat().st_size != member.file_size:
        with archive.open(member) as source, out.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
    assert out.stat().st_size == member.file_size

with out.open("rb") as file:
    hasher = hashlib.sha256()
    crc = 0
    while chunk := file.read(1024 * 1024):
        hasher.update(chunk)
        crc = zlib.crc32(chunk, crc)
    digest = hasher.hexdigest()
assert crc == member.CRC, (crc, member.CRC)
cap = cv2.VideoCapture(str(out))
assert cap.isOpened()
frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
targets = [0, 92925 // 4, 92925 // 2, 3 * 92925 // 4, 92925]
rows = []
for frame in targets:
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    success, image = cap.read()
    rows.append({"requested_frame": frame, "decoded": bool(success),
                 "next_frame": cap.get(cv2.CAP_PROP_POS_FRAMES),
                 "position_msec": cap.get(cv2.CAP_PROP_POS_MSEC),
                 "mean_brightness": float(image.mean()) if success else None})
cap.release()
report = {"protocol": "FINE_BADMINTON_VIDEO_VALIDATION_FREEZE_2026-09-27.md",
          "archive_member": member.filename, "mp4_bytes": out.stat().st_size,
          "mp4_sha256": digest, "opencv_fps": fps,
          "opencv_frame_count": frames, "samples": rows}
path = ROOT / "fine_badminton_exception_video_validation_2026-09-27.json"
path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2), flush=True)
