"""Render public drone hit/drop labels on their nominal video frames."""

import csv
from pathlib import Path

import cv2
import numpy as np

root = Path(r"local/data/public_data/downloads/drone_study_pair_audit_20260924/BD12_Rally1")
events = [r for r in csv.DictReader((root / "1.csv").open(encoding="utf-8-sig")) if r["status"] != "0"]
cap = cv2.VideoCapture(str(root / "1.mp4"))
panels = []
for event in events:
    frame = int(event["frame"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    assert ok
    h, w = image.shape[:2]
    image = cv2.resize(image, (960, 540))
    x = round(float(event["shuttle_x"]) * 960 / w)
    y = round(float(event["shuttle_y"]) * 540 / h)
    cv2.circle(image, (x, y), 12, (0, 0, 255), 3)
    cv2.putText(image, f"frame={frame} status={event['status']} xy=({event['shuttle_x']},{event['shuttle_y']})",
                (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 4)
    cv2.putText(image, f"frame={frame} status={event['status']} xy=({event['shuttle_x']},{event['shuttle_y']})",
                (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
    panels.append(image)
cap.release()
out = Path(__file__).with_name("drone_bd12_rally1_event_overlay_2026-09-24.jpg")
cv2.imwrite(str(out), np.concatenate(panels, axis=0))
print(out)
