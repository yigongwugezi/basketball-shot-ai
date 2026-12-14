"""Illustrative six distinct public train stems; no prevalence inference."""

import io
import json
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent
ARCHIVE = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
OUT = ROOT / "vt_tiny_six_train_gaps_2026-09-23.png"
d = json.loads((ROOT / "vt_tiny_mot_strict_witness_audit_2026-09-23.json").read_text())
selected, seen = [], set()
for ex in d["train"]["examples"]:
    stem = ex["video"].rsplit("_", 1)[0]
    if stem not in seen:
        selected.append(ex)
        seen.add(stem)
    if len(selected) == 6:
        break

with zipfile.ZipFile(ARCHIVE) as z:
    boxes = {}
    for mod in ("00", "01"):
        ann = json.loads(z.read(f"VT-Tiny-MOT/annotations/instances_{mod}_train2017.json"))
        ids = {x["id"]: (x["file_name"].split("/")[0], x["mot_frame_id"]) for x in ann["images"]}
        boxes[mod] = {(ids[a["image_id"]][0], ids[a["image_id"]][1], a["track_id"]): a["bbox"]
                      for a in ann["annotations"] if a["image_id"] in ids}
    sheet = Image.new("RGB", (3 * 240, len(selected) * 2 * 180), "white")
    for k, ex in enumerate(selected):
        video, tid = ex["video"], ex["track_id"]
        left, right = ex["last_ir_frame"], ex["next_ir_frame"]
        frames = [left, (left + right) // 2, right]
        for c, frame in enumerate(frames):
            rgb = boxes["00"].get((video, frame, tid))
            if rgb is None:
                continue
            cx, cy = rgb[0] + rgb[2] / 2, rgb[1] + rgb[3] / 2
            for m, mod in enumerate(("00", "01")):
                path = f"VT-Tiny-MOT/train2017/{video}/{mod}/{frame:05d}.jpg"
                im = Image.open(io.BytesIO(z.read(path))).convert("RGB")
                crop = im.crop((round(cx) - 40, round(cy) - 30, round(cx) + 40, round(cy) + 30)).resize((240, 180))
                draw = ImageDraw.Draw(crop)
                box = boxes[mod].get((video, frame, tid))
                if box:
                    x, y, w, h = box
                    draw.rectangle(((x - cx + 40) * 3, (y - cy + 30) * 3,
                                    (x + w - cx + 40) * 3, (y + h - cy + 30) * 3), outline="red", width=2)
                else:
                    draw.rectangle((105, 75, 135, 105), outline="yellow", width=2)
                draw.text((4, 4), f"{video} {tid} {mod} f{frame} {'GT' if box else 'NO GT'}", fill="lime")
                sheet.paste(crop, (c * 240, (k * 2 + m) * 180))
    sheet.save(OUT)
print([(x["video"], x["track_id"], x["last_ir_frame"], x["next_ir_frame"]) for x in selected])
print(OUT)
