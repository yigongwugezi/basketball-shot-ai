import json
from pathlib import Path
import cv2

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
src = ROOT / "V4_INTERACTION_ANCHOR" / "INTERACTION_ANCHORS_V2_DUAL_WRIST.json"
out = ROOT / "V4_INTERACTION_ANCHOR" / "DUAL_WRIST_REVIEW"
out.mkdir(parents=True, exist_ok=True)
rows = json.loads(src.read_text(encoding="utf-8"))["cases"]
for row in rows:
    if row["evidence"].get("reason") == "consecutive_direct_hand_ball_path" or row.get("anchor") is None:
        continue
    case = int(row["case"])
    anchor = int(row["anchor"]["frame"])
    selected = {item["frame"]: item for item in row["evidence"].get("path", [])}
    tiles = []
    for frame in range(anchor - 5, anchor + 1):
        path = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames" / f"frame_{frame:06d}.jpg"
        image = cv2.imread(str(path))
        item = selected.get(frame)
        if item:
            point = (round(item["xy"][0]), round(item["xy"][1]))
            cv2.circle(image, point, 14, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.putText(image, f"CASE{case:02d} f{frame}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
        tiles.append(cv2.resize(image, (426, 240)))
    target = out / f"CASE_{case:02d}_dual_wrist_anchor.jpg"
    cv2.imwrite(str(target), cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:])]))
    print(target)
