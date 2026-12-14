"""Extract four public TrackNetV2 training matches to the USB research directory."""

import shutil
import zipfile
from pathlib import Path


archive = Path("local/data/public_data/downloads/wasb_reproduction_20260930/TrackNetV2.zip")
root = Path("local/research/WASB_BADMINTON_DEV_20261003/datasets/badminton")
matches = {"match7", "match8", "match10", "match11"}
count = 0
with zipfile.ZipFile(archive) as source:
    for member in source.infolist():
        parts = Path(member.filename).parts
        if (member.is_dir() or len(parts) != 5 or parts[:2] != ("TrackNetV2", "Professional")
                or parts[2] not in matches or parts[3] not in ("csv", "video")):
            continue
        destination = root.joinpath(*parts[2:])
        assert destination.resolve().is_relative_to(root.resolve())
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            assert destination.stat().st_size == member.file_size, destination
            continue
        with source.open(member) as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        count += 1
print("Extracted", count, "new public files to", root)
