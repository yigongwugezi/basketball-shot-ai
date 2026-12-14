"""Read only public Fine-Badminton labels from the Zenodo ZIP via HTTP ranges."""

import hashlib
import json
import zipfile
from pathlib import Path

from inspect_vnl_zip import RangeReader

ROOT = Path(__file__).parent
OUT = Path("local/data/public_data/downloads/fine_badminton_public_audit_20260927")
URL = "https://zenodo.org/api/records/20292976/files/Fine-Badminton.zip/content"

OUT.mkdir(exist_ok=True)
report = {"source": URL, "files": []}
with zipfile.ZipFile(RangeReader(URL)) as archive:
    for member in archive.infolist():
        if member.filename == "README.md" or member.filename.startswith("annotations/") and member.filename.endswith(".csv"):
            data = archive.read(member)
            path = OUT / Path(member.filename).name
            path.write_bytes(data)
            report["files"].append({
                "archive_path": member.filename,
                "saved": str(path),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            })
            print(member.filename, len(data), flush=True)
out = ROOT / "fine_badminton_public_manifest_2026-09-27.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("saved", out)
