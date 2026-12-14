"""Sample public VNL event frames and mark the released coordinates."""

import io
import json
import random
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from inspect_vnl_zip import RangeReader, URL

root = Path(__file__).parent
data = json.loads((root / "vnl_public_all.json").read_text(encoding="utf-8"))
random.seed(20260927)
samples = []
for match in ("bra_fra_menvnl22_1080p", "chn_pol_women_vnl_23_1080p"):
    rows = [r for r in data if r["video"].startswith(match + "/")]
    for label in ("serve", "receive", "set", "spike", "block", "score"):
        choices = [(r, e) for r in rows for e in r["events"] if e["label"] == label]
        samples.append(random.choice(choices))

tile_w, tile_h = 398, 250
sheet = Image.new("RGB", (tile_w * 3, tile_h * 4), "white")
draw = ImageDraw.Draw(sheet)
with zipfile.ZipFile(RangeReader(URL)) as archive:
    for i, (record, event) in enumerate(samples):
        name = f"vnl_1.5/frames_224p/{record['video']}/{event['frame']:06d}.jpg"
        frame = Image.open(io.BytesIO(archive.read(name))).convert("RGB")
        if frame.size != (398, 224):
            raise ValueError((name, frame.size))
        x, y = event["xy"][0] * 398, event["xy"][1] * 224
        col, row = i % 3, i // 3
        sx, sy = col * tile_w, row * tile_h
        sheet.paste(frame, (sx, sy))
        draw.ellipse((sx + x - 5, sy + y - 5, sx + x + 5, sy + y + 5), outline="red", width=2)
        draw.line((sx + x - 9, sy + y, sx + x + 9, sy + y), fill="red", width=2)
        draw.line((sx + x, sy + y - 9, sx + x, sy + y + 9), fill="red", width=2)
        draw.text((sx + 4, sy + 227), f"{record['video'].split('/')[0]} {event['label']} f{event['frame']}", fill="black")
        print(name, event["xy"])
out = root / "vnl_public_event_location_contact_sheet.jpg"
sheet.save(out, quality=90)
print("saved", out)
