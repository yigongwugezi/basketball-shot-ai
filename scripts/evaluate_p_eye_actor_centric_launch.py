#!/usr/bin/env python3
"""Diagnose an actor-centric causal launch certificate on burned clips."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def direct(row: dict) -> bool:
    return row.get("observation_type") != "INTERPOLATED"


def windows(case: Path, event: int) -> list[dict]:
    identity_path = case / "eval" / "V5_CROSS_SOURCE" / "IDENTITY.json"
    if not identity_path.is_file():
        return []
    identity = {int(row["frame_index"]): row for row in load(identity_path).get("track") or []}
    release = load(case / "eval" / "A2_BASELINE" / "FIRST_PASS_X2_X2_2.json")
    pose = {int(row["frame"]): row for row in (release.get("human_ball_release") or {}).get("contact_state_sequence") or []}
    hoop_path = case / "eval" / "V5_OWLV2_HOOP_ABLATION" / "HOOP.json"
    hoop_box = load(hoop_path).get("hoop_xyxy") if hoop_path.is_file() else None
    hoop_center = ((hoop_box[0] + hoop_box[2]) / 2.0, (hoop_box[1] + hoop_box[3]) / 2.0) if hoop_box else None
    rows = []
    for interval in (2, 3):
        for frame in range(event - 15, event + 4):
            start, end = identity.get(frame), identity.get(frame + interval)
            start_pose, end_pose = pose.get(frame), pose.get(frame + interval)
            if not all((start, end, start_pose, end_pose)):
                continue
            wrist0, wrist1 = start_pose.get("wrist"), end_pose.get("wrist")
            elbow0, shoulder0 = start_pose.get("elbow"), start_pose.get("shoulder")
            if not all((wrist0, wrist1, elbow0, shoulder0)):
                continue
            ball0 = (float(start["center_x_px"]), float(start["center_y_px"]))
            ball1 = (float(end["center_x_px"]), float(end["center_y_px"]))
            diameter = max(float(start.get("apparent_short_side_px") or 1.0), 1.0)
            launch = (ball1[0] - ball0[0], ball1[1] - ball0[1])
            forearm = (float(wrist0[0]) - float(elbow0[0]), float(wrist0[1]) - float(elbow0[1]))
            launch_norm, forearm_norm = math.hypot(*launch), math.hypot(*forearm)
            projection = ((launch[0] * forearm[0] + launch[1] * forearm[1]) / forearm_norm / diameter
                          if forearm_norm else 0.0)
            cosine = ((launch[0] * forearm[0] + launch[1] * forearm[1]) / launch_norm / forearm_norm
                      if launch_norm and forearm_norm else 0.0)
            start_distance = math.dist(ball0, wrist0) / diameter
            end_distance = math.dist(ball1, wrist1) / diameter
            separation_gain = end_distance - start_distance
            displacement = launch_norm / diameter
            image_up = -launch[1] / diameter
            goal = (hoop_center[0] - ball0[0], hoop_center[1] - ball0[1]) if hoop_center else None
            goal_norm = math.hypot(*goal) if goal else 0.0
            goal_projection = ((launch[0] * goal[0] + launch[1] * goal[1]) / goal_norm / diameter
                               if goal_norm else None)
            goal_cosine = ((launch[0] * goal[0] + launch[1] * goal[1]) / launch_norm / goal_norm
                           if launch_norm and goal_norm else None)
            future_distances = []
            future_ball_points = []
            for later in range(frame + interval + 1, frame + interval + 9):
                later_ball, later_pose = identity.get(later), pose.get(later)
                if later_ball and later_pose and later_pose.get("wrist") and direct(later_ball):
                    later_diameter = max(float(later_ball.get("apparent_short_side_px") or diameter), 1.0)
                    future_distances.append(math.dist(
                        (float(later_ball["center_x_px"]), float(later_ball["center_y_px"])), later_pose["wrist"]
                    ) / later_diameter)
                    future_ball_points.append((float(later_ball["center_x_px"]), float(later_ball["center_y_px"])))
            persistent_separated = sum(value >= 2.5 for value in future_distances)
            recontact = any(value <= 1.25 for value in future_distances)
            goal_progress = (None if not hoop_center or not future_ball_points else
                             (math.dist(ball0, hoop_center) - math.dist(future_ball_points[-1], hoop_center)) / diameter)
            max_goal_progress = (None if not hoop_center or not future_ball_points else max(
                (math.dist(ball0, hoop_center) - math.dist(point, hoop_center)) / diameter
                for point in future_ball_points
            ))
            certificate = (direct(start) and direct(end) and start_distance <= 2.0 and
                           displacement >= 1.5 and separation_gain >= 1.0 and
                           projection >= 0.25 and image_up >= 0.25)
            certificate_v2 = (certificate and goal_cosine is not None and goal_cosine >= 0.25 and
                              persistent_separated >= 3 and not recontact)
            rows.append({
                "frame": frame, "interval": interval,
                "direct_endpoints": [direct(start), direct(end)],
                "start_wrist_distance_diameters": round(start_distance, 4),
                "separation_gain_diameters": round(separation_gain, 4),
                "ball_displacement_diameters": round(displacement, 4),
                "forearm_projection_diameters": round(projection, 4),
                "forearm_alignment_cosine": round(cosine, 4),
                "image_up_displacement_diameters": round(image_up, 4),
                "goal_projection_diameters": None if goal_projection is None else round(goal_projection, 4),
                "goal_alignment_cosine": None if goal_cosine is None else round(goal_cosine, 4),
                "future_direct_distance_samples": len(future_distances),
                "persistent_separated_frames": persistent_separated,
                "recontact_within_eight_frames": recontact,
                "goal_progress_to_last_diameters": None if goal_progress is None else round(goal_progress, 4),
                "maximum_goal_progress_diameters": None if max_goal_progress is None else round(max_goal_progress, 4),
                "ball_starts_above_shoulder": ball0[1] < float(shoulder0[1]),
                "hypothesis_certificate": certificate,
                "hypothesis_certificate_v2": certificate_v2,
            })
    return rows


def render(case: Path, event: int, certificate: dict | None, destination: Path) -> None:
    identity = {int(row["frame_index"]): row for row in load(case / "eval" / "V5_CROSS_SOURCE" / "IDENTITY.json").get("track") or []}
    release = load(case / "eval" / "A2_BASELINE" / "FIRST_PASS_X2_X2_2.json")
    pose = {int(row["frame"]): row for row in (release.get("human_ball_release") or {}).get("contact_state_sequence") or []}
    center = int(certificate["frame"]) if certificate else event
    panels = []
    for frame in range(center - 2, center + 5):
        image = cv2.imread(str(case / "frames" / f"frame_{frame:06d}.jpg"))
        if image is None:
            continue
        ball, body = identity.get(frame), pose.get(frame)
        if ball:
            cv2.circle(image, (round(ball["center_x_px"]), round(ball["center_y_px"])), 12, (255, 255, 0), 3)
        if body and body.get("wrist") and body.get("elbow") and body.get("shoulder"):
            shoulder, elbow, wrist = [tuple(map(round, body[key])) for key in ("shoulder", "elbow", "wrist")]
            cv2.line(image, shoulder, elbow, (0, 255, 0), 3)
            cv2.line(image, elbow, wrist, (0, 255, 0), 3)
            cv2.circle(image, wrist, 7, (0, 255, 0), -1)
        cv2.putText(image, f"frame {frame}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        panels.append(cv2.resize(image, (426, 240)))
    if panels:
        destination.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(destination), cv2.hconcat(panels))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--event-map", required=True, type=Path)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--render-dir", type=Path)
    args = parser.parse_args()
    events = {row["benchmark"]: int(row["proposal_peak_frame"]) for row in load(args.event_map)["cases"]}
    predictions = []
    for name, event in events.items():
        rows = windows(args.benchmark / name, event)
        passing = [row for row in rows if row["hypothesis_certificate"]]
        passing_v2 = [row for row in rows if row["hypothesis_certificate_v2"]]
        predictions.append({
            "candidate_id": name,
            "event_frame": event,
            "status": "CERTIFIED" if passing else "WITHHELD",
            "first_certificate": min(passing, key=lambda row: row["frame"], default=None),
            "status_v2": "CERTIFIED" if passing_v2 else "WITHHELD",
            "first_certificate_v2": min(passing_v2, key=lambda row: row["frame"], default=None),
            "window_count": len(rows),
            "windows": rows,
        })
        if args.render_dir and (case_path := args.benchmark / name).joinpath("eval", "V5_CROSS_SOURCE", "IDENTITY.json").is_file():
            render(case_path, event, min(passing, key=lambda row: row["frame"], default=None),
                   args.render_dir / f"{name}.jpg")
    signals_path = args.benchmark.parent / "ACTOR_CENTRIC_LAUNCH_SIGNALS_V1.json"
    save(signals_path, {
        "ground_truth_read": False,
        "hypothesis": "Direct ball motion must begin near the selected wrist and project both along the forearm and upward while wrist separation grows.",
        "thresholds": {"start_wrist_distance_max_diameters": 2.0, "displacement_min_diameters": 1.5,
                       "separation_gain_min_diameters": 1.0, "forearm_projection_min_diameters": 0.25,
                       "image_up_min_diameters": 0.25, "goal_alignment_cosine_min": 0.25,
                       "persistent_separated_frames_min": 3, "persistence_horizon_frames": 8,
                       "recontact_distance_max_diameters": 1.25},
        "cases": predictions,
    })

    labels = {row["candidate_id"]: row["label"] for row in load(args.gt)["cases"]}
    for row in predictions:
        row["label"] = labels[row["candidate_id"]]
        row["correct"] = ((row["status"] == "CERTIFIED") == (row["label"] == "TARGET_JUMP_SHOT"))
        row["correct_v2"] = ((row["status_v2"] == "CERTIFIED") == (row["label"] == "TARGET_JUMP_SHOT"))
    positives = [row for row in predictions if row["label"] == "TARGET_JUMP_SHOT"]
    negatives = [row for row in predictions if row["label"] != "TARGET_JUMP_SHOT"]
    result = {
        "schema_version": "P_EYE_ACTOR_CENTRIC_LAUNCH_DIAGNOSTIC_V1",
        "status": "BURNED_HYPOTHESIS_DIAGNOSTIC_ONLY",
        "target_certified": sum(row["status"] == "CERTIFIED" for row in positives),
        "target_count": len(positives),
        "negative_withheld": sum(row["status"] == "WITHHELD" for row in negatives),
        "negative_count": len(negatives),
        "target_certified_v2": sum(row["status_v2"] == "CERTIFIED" for row in positives),
        "negative_withheld_v2": sum(row["status_v2"] == "WITHHELD" for row in negatives),
        "cases": [{key: value for key, value in row.items() if key != "windows"} for row in predictions],
    }
    save(args.benchmark.parent / "ACTOR_CENTRIC_LAUNCH_DIAGNOSTIC_V1.json", result)
    print(json.dumps({key: value for key, value in result.items() if key not in {"cases"}}, indent=2))


if __name__ == "__main__":
    main()
