"""Show a suspicious ID gap in public SMOT4SB training video 0011."""

import io
import json
import zipfile
from PIL import Image, ImageDraw

ANN = r"local/data/public_data/SMOT4SB_phase2_annotations.zip"
MEDIA = r"local/data/public_data/SMOT4SB_phase1_train_0011.zip"
OUT = r"research/smot4sb_public_gap_contact_2026-09-23.png"

d = json.loads(zipfile.ZipFile(ANN).read("train.json"))
images = {x["id"]: x for x in d["images"]}
by_frame = {}
for a in d["annotations"]:
    im = images[a["image_id"]]
    if im["video_id"] == 11:
        by_frame.setdefault(im["frame_id"], []).append(a)

frames = [133, 134, 135, 136, 140, 145, 149, 150]
sheet = Image.new("RGB", (1920, 2160), "white")
with zipfile.ZipFile(MEDIA) as z:
    for j, frame in enumerate(frames):
        im = Image.open(io.BytesIO(z.read(f"{frame:05d}.jpg"))).convert("RGB")
        # Whole-image view, showing any abrupt scene change at the gap endpoint.
        full = im.resize((960, 540))
        draw = ImageDraw.Draw(full)
        for a in by_frame.get(frame, []):
            if a["track_id"] != 58:
                continue
            x, y, w, h = a["bbox"]
            draw.rectangle((x / 4, y / 4, (x + w) / 4, (y + h) / 4), outline="red", width=3)
        draw.text((10, 10), f"frame {frame}, ID58 {'GT' if any(a['track_id']==58 for a in by_frame.get(frame,[])) else 'NO GT'}", fill="red", stroke_width=1, stroke_fill="white")
        col = j % 2
        row = j // 2
        sheet.paste(full, (col * 960, row * 540))
sheet.save(OUT)
print(OUT)
