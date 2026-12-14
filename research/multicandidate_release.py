"""Research replay of a full-clip release search on normal analyze_video outputs."""
import argparse
import hashlib
import json
import os
from math import dist, isfinite
from pathlib import Path
from statistics import median


def observations(eye, side):
    poses = {row["frame_index"]: row.get("pose") or {} for row in eye.get("pose_track") or []}
    shoulder, wrist = (5, 9) if side == "left" else (6, 10)
    samples = {}
    for ball in eye.get("track") or []:
        frame = ball["frame_index"]
        pose = poses.get(frame, {})
        direct = (ball.get("x2_3_provenance") or {}).get(
            "direct", str(ball.get("observation_type")).startswith("OBSERVED"))
        points, conf = pose.get("keypoints") or [], pose.get("confidence") or []
        size = ball.get("apparent_short_side_px")
        if not direct or not size or size <= 0 or len(points) != 17 or len(conf) != 17:
            continue
        if min(conf[wrist], conf[shoulder]) < .25:
            continue
        xy = (ball.get("center_x_px"), ball.get("center_y_px"))
        if any(v is None or not isfinite(v) for v in (*xy, size, *points[wrist], *points[shoulder])):
            continue
        samples[frame] = (xy, size, dist(xy, points[wrist]) / size,
                          (points[shoulder][1] - points[wrist][1]) / size)
    return samples


def search_side(samples, side, fps):
    # Search for a wrist-to-ball distance crossing followed by upward free flight.
    horizon = max(4, round(.20 * fps))
    events = []
    for frame, (xy, size, distance, elevation) in samples.items():
        if distance < 1.4 or elevation < .4:
            continue
        before = [f for f in range(frame - horizon, frame) if f in samples]
        after = [f for f in range(frame + 1, frame + horizon + 1) if f in samples]
        if min(len(before), len(after)) < 3 or frame - before[-1] > 2:
            continue
        if samples[before[-1]][2] >= 1.4 or median(samples[f][2] for f in before) > 1.35:
            continue
        separation = median(samples[f][2] for f in after)
        rise = (xy[1] - samples[after[-1]][0][1]) / size
        if separation < 2 or rise < .75:
            continue
        path = [before[-1], frame, *after]
        lengths = [dist(samples[a][0], samples[b][0]) for a, b in zip(path, path[1:])]
        if any(length > 3.5 * size * (b-a) for length, a, b in zip(lengths, path, path[1:])):
            continue
        continuity = dist(samples[path[0]][0], samples[path[-1]][0]) / max(sum(lengths), .001)
        if continuity < .75:
            continue
        score = continuity + min(separation / 4, 1) + min(rise / 3, 1)
        events.append(dict(frame=frame, side=side, score=round(score, 4),
                           previous_contact_proxy=before[-1], last_flight_observation=after[-1]))
    return events


def people_tracks(clip, model):
    import cv2
    cap = cv2.VideoCapture(str(clip))
    tracks = []
    frame = 0
    try:
        while True:
            images = []
            for _ in range(8):
                ok, image = cap.read()
                if not ok:
                    break
                images.append(image)
            if not images:
                break
            for detection in model.predict(images, verbose=False, imgsz=640):
                available = set(range(len(tracks)))
                for box, pose in zip(detection.boxes.xyxy.tolist(), detection.keypoints.data.tolist()):
                    center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
                    height = max(1, box[3]-box[1])
                    eligible = [(dist(center, tracks[i]["center"])/height, i) for i in available
                                if frame-tracks[i]["last"] <= 3]
                    distance, index = min(eligible, default=(1, -1))
                    if distance < .25:
                        available.remove(index)
                        track = tracks[index]
                    else:
                        track = {"poses": []}
                        tracks.append(track)
                    track.update(center=center, last=frame)
                    track["poses"].append(dict(frame_index=frame, pose=dict(
                        keypoints=[p[:2] for p in pose], confidence=[p[2] for p in pose])))
                frame += 1
    finally:
        cap.release()
    return [track["poses"] for track in tracks if len(track["poses"]) >= 7]


def locate(response, extra_poses=None):
    eye = response.get("p_eye") or {}
    old = eye.get("strict_release_frame") if eye.get("evidence_status") == "AVAILABLE" else None
    fps = response["metadata"]["fps"]
    candidates = sorted((c for side in ("left", "right")
                         for c in search_side(observations(eye, side), side, fps)),
                        key=lambda c: -c["score"])
    if not candidates and extra_poses is not None:
        for index, poses in enumerate(extra_poses()):
            alternative = dict(track=eye.get("track"), pose_track=poses)
            for side in ("left", "right"):
                for event in search_side(observations(alternative, side), side, fps):
                    candidates.append(dict(event, person_track=index))
        candidates.sort(key=lambda c: -c["score"])
    best = candidates[0] if candidates else None
    ambiguous = best and any(abs(c["frame"]-best["frame"]) > .25*fps
                             and best["score"]-c["score"] < .2 for c in candidates[1:])
    if best and not ambiguous:
        return dict(baseline=old, prediction=best["frame"], decision="full_clip_crossing", candidates=candidates)
    # A sudden ball-track jump while both wrists remain below the shoulders
    # conflicts with an overhead shooting release. Defer that estimate.
    if old is not None:
        left, right = (observations(eye, side) for side in ("left", "right"))
        if old in left and old in right and old-1 in left:
            xy, size, _, elevation = left[old]
            jump = dist(xy, left[old-1][0]) / size
            if max(elevation, right[old][3]) < 0 and jump > 2:
                return dict(baseline=old, prediction=None, decision="track_jump_below_shoulders",
                            candidates=candidates)
    return dict(baseline=old, prediction=old, decision="ambiguous" if ambiguous else "no_crossing",
                candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--people", action="store_true", help="re-detect people when the initial wrist track yields no crossing")
    args = parser.parse_args()
    processing = args.batch / "processing"
    model = None
    if args.people:
        os.environ["YOLO_CONFIG_DIR"] = str(args.batch / "Ultralytics")
        os.environ["TEMP"] = os.environ["TMP"] = str(processing / "temp")
        from ultralytics import YOLO
        model = YOLO(str(Path(__file__).resolve().parents[1] / "yolo11n-pose.pt"))
    plan = "normal_entry_full_plan.json" if args.full else "normal_entry_sample_plan.json"
    cases = json.loads((processing / plan).read_text(encoding="utf8"))["cases"]
    # Only DONE entries have finished writing their JSON while the batch is running.
    completed = set()
    sample = json.loads((processing / "normal_entry_sample_plan.json").read_text(encoding="utf8"))
    if "NORMAL_ENTRY_SAMPLE_BATCH_COMPLETE" in (processing / "normal_entry.stdout.log").read_text(encoding="utf8"):
        completed.update(c["candidate_id"] for c in sample["cases"])
    for log in ("normal_entry.stdout.log", "normal_entry_full.stdout.log"):
        for line in (processing / log).read_text(encoding="utf8").splitlines():
            if line.startswith("DONE "):
                completed.add(line.split()[1])
    results = {}
    for case in cases:
        key = case["candidate_id"]
        if key in completed:
            payload = json.loads((processing / "normal_entry_480p" / (key+".json")).read_text(encoding="utf8"))
            result = locate(payload["response"], (lambda: people_tracks(case["clip_path"], model)) if model else None)
            start = case["clip_start_frame"]
            result["original_frame"] = start + result["prediction"] if result["prediction"] is not None else None
            results[key] = result
    output = dict(version="research-v1", multi_person=args.people, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  planned=len(cases), processed=len(results), results=results)
    destination = args.batch / "reports" / ("multicandidate_v1_full.json" if args.full else "multicandidate_v1_42.json")
    if args.people:
        destination = destination.with_stem(destination.stem + "_people")
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2), encoding="utf8")
    temp.replace(destination)
    print(destination, len(results))


if __name__ == "__main__":
    main()
