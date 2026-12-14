"""Show first and middle RGB frames for test videos sharing a train filename stem."""

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ARCHIVE = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
OUT = Path(__file__).with_name("vt_tiny_split_source_overlap_2026-09-23.png")

with zipfile.ZipFile(ARCHIVE) as z:
    groups = {}
    for split in ("train", "test"):
        data = json.loads(z.read(f"VT-Tiny-MOT/annotations/instances_00_{split}2017.json"))
        by_video = defaultdict(list)
        for item in data["images"]:
            by_video[item["file_name"].split("/")[0]].append(item["file_name"])
        groups[split] = {k: sorted(v) for k, v in by_video.items()}
    stems = sorted({v.rsplit("_", 1)[0] for v in groups["train"]} &
                   {v.rsplit("_", 1)[0] for v in groups["test"]})
    sheet = Image.new("RGB", (640, 180 * len(stems)), "black")
    draw = ImageDraw.Draw(sheet)
    for row, stem in enumerate(stems):
        for col, split in enumerate(("train", "test")):
            video = sorted(v for v in groups[split] if v.startswith(stem + "_"))[0]
            files = groups[split][video]
            member = f"VT-Tiny-MOT/{split}2017/{files[len(files) // 2]}"
            with Image.open(io.BytesIO(z.read(member))) as image:
                thumb = image.convert("RGB").resize((320, 180))
            sheet.paste(thumb, (col * 320, row * 180))
            draw.rectangle((col * 320, row * 180, col * 320 + 319, row * 180 + 19),
                           fill="black")
            draw.text((col * 320 + 3, row * 180 + 3), f"{split}: {video}", fill="white")
    sheet.save(OUT)
print(OUT)
