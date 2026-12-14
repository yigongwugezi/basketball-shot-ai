"""Deterministic visual audit of public hit/ball visibility labels."""

import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OUT = Path(__file__).parent / "public_amateur_hit_visibility_qa_2026-09-24"
OUT.mkdir(exist_ok=True)


def rows(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))


audit = []
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        names = set(archive.namelist())
        matches = sorted({p.split("/player_hit/")[0] for p in names if "/player_hit/" in p and p.endswith(".csv")})
        for match in matches:
            candidates = {0: [], 1: []}
            for hit_path in sorted(p for p in names if p.startswith(match + "/player_hit/") and p.endswith(".csv")):
                stem = Path(hit_path).name.removesuffix(".mp4_player_hit.csv")
                ball_path = f"{match}/ball_trajectory/{stem}_ball.csv"
                video_path = f"{match}/rally_video/{stem}.mp4"
                if ball_path not in names or video_path not in names:
                    continue
                ball = {int(r["Frame"]): r for r in rows(archive, ball_path)}
                for hit in rows(archive, hit_path):
                    frame = int(hit["frame"])
                    if int(hit["player_hit"]) > 0 and frame in ball:
                        state = int(ball[frame]["Visibility"])
                        candidates[state].append((video_path, frame, ball[frame]))
            selected = []
            for state in (0, 1):
                items = sorted(candidates[state], key=lambda x: (x[0], x[1]))
                for k in range(min(4, len(items))):
                    selected.append((state, *items[(k * len(items) + len(items) // 2) // 4]))
            tiles = []
            for state, video_path, frame, label in selected:
                with tempfile.TemporaryDirectory() as temp:
                    source = Path(temp) / "sample.mp4"
                    source.write_bytes(archive.read(video_path))
                    cap = cv2.VideoCapture(str(source))
                    frames = []
                    for offset in (-2, 0, 2):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame + offset))
                        ok, img = cap.read()
                        if not ok:
                            img = np.zeros((216, 384, 3), dtype=np.uint8)
                        h, w = img.shape[:2]
                        img = cv2.resize(img, (384, 216))
                        if offset == 0 and state == 1:
                            x = round(int(label["X"]) * 384 / w)
                            y = round(int(label["Y"]) * 216 / h)
                            cv2.circle(img, (x, y), 8, (0, 0, 255), 2)
                        cv2.putText(img, f"{Path(video_path).stem} f{frame + offset} vis={state}", (7, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 0, 0), 3)
                        cv2.putText(img, f"{Path(video_path).stem} f{frame + offset} vis={state}", (7, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
                        frames.append(img)
                    cap.release()
                tiles.append(np.concatenate(frames, axis=1))
                audit.append({"match": match, "video": video_path, "frame": frame,
                              "visibility": state, "x": label["X"], "y": label["Y"]})
            if tiles:
                cv2.imwrite(str(OUT / (match.replace("/", "_") + ".jpg")), np.concatenate(tiles, axis=0))

(OUT / "sample_manifest.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps({"samples": len(audit), "per_match": {m: sum(a["match"] == m for a in audit)
                   for m in sorted({a["match"] for a in audit})}}, indent=2))
