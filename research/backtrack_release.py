"""Research-only backward template tracking from an observed ball in upward flight."""
from math import dist, hypot
from statistics import median

import cv2
import numpy as np

from multicandidate_release import observations


def backward_step(current, previous, center, velocity, diameter):
    # The template covers the ball center to reduce surrounding background.
    radius = max(3, round(0.43 * diameter))
    search = max(4, round(0.85 * diameter))
    h, w = previous.shape
    x, y = (round(v) for v in center)
    px, py = (round(v - d) for v, d in zip(center, velocity))
    if min(x, y, w-1-x, h-1-y) < radius:
        return None
    template = current[y-radius:y+radius+1, x-radius:x+radius+1]
    x0, y0 = max(0, px-search-radius), max(0, py-search-radius)
    region = previous[y0:min(h, py+search+radius+1), x0:min(w, px+search+radius+1)]
    if min(region.shape) < 2*radius+1 or template.std() < 6:
        return None
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, peak = cv2.minMaxLoc(scores)
    if score < 0.55:
        return None
    return (x0 + peak[0] + radius, y0 + peak[1] + radius), score


def estimate(response, clip, prior):
    if prior["decision"] != "no_crossing":
        return prior["prediction"], []
    eye = response.get("p_eye") or {}
    side = (response.get("action_sequence") or {}).get("shooting_side")
    if side not in ("left", "right"):
        return prior["prediction"], []
    samples = observations(eye, side)
    poses = {r["frame_index"]: r.get("pose") or {} for r in eye.get("pose_track", [])}
    wrist = 9 if side == "left" else 10
    horizon = max(4, round(0.30 * response["metadata"]["fps"]))
    frames = []
    candidates = []
    for n in sorted(samples):
        if n+1 not in samples or n+2 not in samples:
            continue
        center, diameter, separation, elevation = samples[n]
        end = samples[n+2][0]
        velocity = tuple((b-a)/2 for a, b in zip(center,end))
        if not (1.6 <= separation <= 7 and elevation >= 0.4 and velocity[1] < -0.18*diameter):
            continue
        if hypot(*velocity) > 2.5*diameter or dist(samples[n+1][0], np.add(center,velocity)) > 0.45*diameter:
            continue
        if not frames:
            cap = cv2.VideoCapture(str(clip))
            try:
                while True:
                    ok, im = cap.read()
                    if not ok:
                        break
                    frames.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
            finally:
                cap.release()
        if n >= len(frames):
            continue
        scores = []
        distances = {n: separation}
        for f in range(n-1, max(-1, n-horizon-1), -1):
            match = backward_step(frames[f+1],frames[f],center,velocity,diameter)
            pose = poses.get(f,{})
            confidence = pose.get("confidence") or []
            points = pose.get("keypoints") or []
            if match is None or len(confidence)!=17 or len(points)!=17 or confidence[wrist]<0.25:
                break
            previous, score = match
            velocity = np.subtract(center,previous)
            center = previous
            scores.append(score)
            distances[f] = dist(previous, points[wrist])/diameter
            if f+2 in distances and max(distances[f],distances[f+1]) < 1.4 <= distances[f+2]:
                candidates.append(dict(frame=f+2, anchor=n, similarity=round(median(scores),4)))
                break
    if not candidates or max(c["frame"] for c in candidates)-min(c["frame"] for c in candidates)>2:
        return prior["prediction"], candidates
    return max(candidates,key=lambda c:c["similarity"])["frame"], candidates
