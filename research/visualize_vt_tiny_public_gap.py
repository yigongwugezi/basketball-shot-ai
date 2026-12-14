"""Make a public RGB/IR gap contact sheet for manual label-semantic inspection."""

import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


ARCHIVE = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
VIDEO, TRACK, FRAMES = "DJI_0309_4", 303000, [2212, 2213, 2216, 2219, 2220]
OUT = Path(__file__).with_name("vt_tiny_public_gap_contact_2026-09-23.png")


with zipfile.ZipFile(ARCHIVE) as z:
    boxes = {}
    for modality in ("00", "01"):
        d = json.loads(z.read(f"VT-Tiny-MOT/annotations/instances_{modality}_test2017.json"))
        ids = {i["id"]: i["mot_frame_id"] for i in d["images"]
               if i["file_name"].startswith(VIDEO + "/")}
        boxes[modality] = {ids[a["image_id"]]: a["bbox"] for a in d["annotations"]
                            if a["image_id"] in ids and a["track_id"] == TRACK}
    sheet = Image.new("RGB", (5 * 192, 2 * 192), "white")
    for col, frame in enumerate(FRAMES):
        rgb = boxes["00"][frame]
        cx, cy = rgb[0] + rgb[2] / 2, rgb[1] + rgb[3] / 2
        for row, modality in enumerate(("00", "01")):
            path = f"VT-Tiny-MOT/test2017/{VIDEO}/{modality}/{frame:05d}.jpg"
            im = Image.open(io.BytesIO(z.read(path))).convert("RGB")
            crop = im.crop((round(cx) - 32, round(cy) - 32, round(cx) + 32, round(cy) + 32))
            crop = crop.resize((192, 192))
            draw = ImageDraw.Draw(crop)
            box = boxes[modality].get(frame)
            if box:
                x, y, w, h = box
                draw.rectangle(((x - cx + 32) * 3, (y - cy + 32) * 3,
                                (x + w - cx + 32) * 3, (y + h - cy + 32) * 3),
                               outline="red", width=2)
            else:
                draw.rectangle((81, 81, 111, 111), outline="yellow", width=2)
            draw.text((4, 4), f"{modality} {frame} {'GT' if box else 'NO GT'}", fill="lime")
            sheet.paste(crop, (col * 192, row * 192))
    sheet.save(OUT)
    print(OUT)
