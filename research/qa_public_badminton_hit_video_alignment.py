"""Check archive video/CSV lengths and draw one visible hit per amateur domain."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import cv2


def read_csv(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    result = {}
    for domain in ("am_singles", "am_doubles"):
        rows = []
        with zipfile.ZipFile(args.archives / f"{domain}.zip") as archive:
            names = set(archive.namelist())
            for video in sorted(n for n in names if "/rally_video/" in n and n.endswith(".mp4")):
                match = video.split("/rally_video/")[0]
                stem = Path(video).stem
                hit_name = f"{match}/player_hit/{stem}.mp4_player_hit.csv"
                ball_name = f"{match}/ball_trajectory/{stem}_ball.csv"
                if hit_name not in names or ball_name not in names:
                    continue
                local = args.scratch / domain / Path(match).name / f"{stem}.mp4"
                local.parent.mkdir(parents=True, exist_ok=True)
                if not local.exists():
                    with archive.open(video) as source, local.open("wb") as target:
                        for chunk in iter(lambda: source.read(1 << 20), b""):
                            target.write(chunk)
                cap = cv2.VideoCapture(str(local))
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                hits, balls = read_csv(archive, hit_name), read_csv(archive, ball_name)
                ball_frames = [int(r["Frame"]) for r in balls]
                item = {"video": video, "video_frames": count, "hit_rows": len(hits),
                        "ball_rows": len(balls), "resolution": [width, height], "fps": fps,
                        "hit_length_matches_video": count == len(hits),
                        "ball_frame_indices_in_video": all(0 <= f < count for f in ball_frames),
                        "ball_frame_indices_unique": len(ball_frames) == len(set(ball_frames))}
                if not rows:
                    visible = {int(r["Frame"]): r for r in balls if int(r["Visibility"]) == 1}
                    target = next((int(r["frame"]) for r in hits
                                   if int(r["player_hit"]) > 0 and int(r["frame"]) in visible
                                   and 10 < int(r["frame"]) < count - 10), None)
                    if target is not None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                        ok, frame = cap.read()
                        if ok:
                            xy = visible[target]
                            x, y = int(float(xy["X"])), int(float(xy["Y"]))
                            cv2.circle(frame, (x, y), 18, (0, 0, 255), 2)
                            cv2.putText(frame, f"frame {target} GT ball ({x},{y}) hit", (20, 40),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            image_path = args.scratch / f"{domain}_hit_gt_sample.png"
                            cv2.imwrite(str(image_path), frame)
                            item["sample"] = {"frame": target, "ball_xy": [x, y], "image": str(image_path)}
                cap.release()
                rows.append(item)
        result[domain] = rows
        print(domain, len(rows), sum(r["hit_length_matches_video"] and r["ball_frame_indices_in_video"]
                                     and r["ball_frame_indices_unique"] for r in rows), flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
