from __future__ import annotations

import math
from typing import Any

from backend.running_analysis import _angle, _median, _midpoint, _percentile, _point, _visible


SIDES = {
    "left": {"shoulder": 5, "hip": 11, "knee": 13, "ankle": 15},
    "right": {"shoulder": 6, "hip": 12, "knee": 14, "ankle": 16},
}


def _preferred_side(frames: list[dict[str, Any]]) -> str:
    scores = {side: 0.0 for side in SIDES}
    for frame in frames:
        pose = frame.get("pose")
        kp = pose.get("keypoints") if pose else []
        for side, joints in SIDES.items():
            scores[side] += sum(float(kp[index].get("confidence", 0)) for index in joints.values() if index < len(kp))
    return max(scores, key=scores.get)


def _frame_metric(frame: dict[str, Any], side: str) -> dict[str, Any] | None:
    pose = frame.get("pose")
    kp = pose.get("keypoints") if pose else []
    joints = SIDES[side]
    if not all(_visible(kp, joints[name]) for name in ("shoulder", "hip", "knee", "ankle")):
        return None
    shoulder, hip, knee, ankle = (_point(kp, joints[name]) for name in ("shoulder", "hip", "knee", "ankle"))
    body_height = ankle[1] - shoulder[1]
    if body_height <= 30:
        return None
    knee_angle = _angle(hip, knee, ankle)
    hip_angle = _angle(shoulder, hip, knee)
    if knee_angle is None or hip_angle is None:
        return None
    return {
        "frame_index": int(frame["frame_index"]),
        "time_s": float(frame["time_s"]),
        "body_height": body_height,
        "hip_x": hip[0],
        "hip_y": hip[1],
        "knee_angle_deg": knee_angle,
        "hip_angle_deg": hip_angle,
        "trunk_lean_deg": abs(math.degrees(math.atan2(shoulder[0] - hip[0], max(hip[1] - shoulder[1], 1e-6)))),
        "hip_relative_knee_body_heights": (hip[1] - knee[1]) / body_height,
}


def _returns_to_start(start: dict[str, Any], end: dict[str, Any]) -> bool:
    scale = max((abs(float(start["body_height"])) + abs(float(end["body_height"]))) / 2, 1)
    shift = math.hypot(float(end["hip_x"]) - float(start["hip_x"]), float(end["hip_y"]) - float(start["hip_y"]))
    return shift / scale <= 0.18


def _detect_repetitions(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(metrics) < 10:
        return []
    angles = [float(item["knee_angle_deg"]) for item in metrics]
    smooth = [
        _median(angles[max(0, index - 2):index + 3]) or angles[index]
        for index in range(len(angles))
    ]
    standing = _percentile(smooth, 0.9) or 170
    enter, exit_angle = standing - 20, standing - 10
    repetitions: list[dict[str, Any]] = []
    active = False
    standing_ready = False
    start_index = bottom_index = 0

    for index, angle in enumerate(smooth):
        if not active and angle >= exit_angle:
            standing_ready = True
        if not active and standing_ready and angle < enter:
            active = True
            standing_ready = False
            start_index = max(0, index - 1)
            bottom_index = index
            continue
        if not active:
            continue
        if angle < smooth[bottom_index] or (angle == smooth[bottom_index] and angles[index] < angles[bottom_index]):
            bottom_index = index
        if angle < exit_angle and not (index == len(smooth) - 1 and angles[index] >= exit_angle):
            continue
        start, bottom, end = metrics[start_index], metrics[bottom_index], metrics[index]
        duration = end["time_s"] - start["time_s"]
        excursion = standing - smooth[bottom_index]
        if 0.5 <= duration <= 8 and excursion >= 30 and _returns_to_start(start, end):
            complete = smooth[bottom_index] <= 115 and bottom["hip_relative_knee_body_heights"] >= -0.06
            repetitions.append({
                "start_frame": start["frame_index"],
                "bottom_frame": bottom["frame_index"],
                "end_frame": end["frame_index"],
                "start_time_s": start["time_s"],
                "bottom_time_s": bottom["time_s"],
                "end_time_s": end["time_s"],
                "duration_s": round(duration, 2),
                "bottom_knee_angle_deg": round(smooth[bottom_index], 1),
                "bottom_hip_relative_knee_body_heights": round(bottom["hip_relative_knee_body_heights"], 3),
                "bottom_trunk_lean_deg": round(bottom["trunk_lean_deg"], 1),
                "complete": complete,
                "depth_label": "达到判定深度" if complete else "没有蹲到判定深度",
            })
        active = False
    return repetitions


def _detect_front_repetitions(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Count fixed-camera front-view cycles without treating 2D knee angle as depth."""
    if len(metrics) < 10:
        return []
    scale = _median([float(item["body_height"]) for item in metrics]) or 1
    raw = [float(item["hip_y"]) / scale for item in metrics]
    smooth = [
        _median(raw[max(0, index - 2):index + 3]) or raw[index]
        for index in range(len(raw))
    ]
    standing = _percentile(smooth, 0.1) or min(smooth)
    bottom = _percentile(smooth, 0.9) or max(smooth)
    excursion = bottom - standing
    if excursion < 0.10:
        return []
    enter = standing + max(0.06, excursion * 0.35)
    exit_height = standing + max(0.03, excursion * 0.18)
    repetitions: list[dict[str, Any]] = []
    active = standing_ready = False
    start_index = bottom_index = 0

    for index, value in enumerate(smooth):
        if not active and value <= exit_height:
            standing_ready = True
        if not active and standing_ready and value > enter:
            active = True
            standing_ready = False
            start_index = max(0, index - 1)
            bottom_index = index
            continue
        if not active:
            continue
        if value > smooth[bottom_index]:
            bottom_index = index
        if value > exit_height:
            continue
        start, bottom_item, end = metrics[start_index], metrics[bottom_index], metrics[index]
        duration = end["time_s"] - start["time_s"]
        if 0.5 <= duration <= 8 and smooth[bottom_index] - standing >= 0.10 and _returns_to_start(start, end):
            repetitions.append({
                "start_frame": start["frame_index"],
                "bottom_frame": bottom_item["frame_index"],
                "end_frame": end["frame_index"],
                "start_time_s": start["time_s"],
                "bottom_time_s": bottom_item["time_s"],
                "end_time_s": end["time_s"],
                "duration_s": round(duration, 2),
                "bottom_knee_angle_deg": round(bottom_item["knee_angle_deg"], 1),
                "bottom_hip_relative_knee_body_heights": round(bottom_item["hip_relative_knee_body_heights"], 3),
                "bottom_trunk_lean_deg": round(bottom_item["trunk_lean_deg"], 1),
                "complete": False,
                "depth_label": "正面拍摄，只计次数",
            })
        active = False
    return repetitions


def _camera_view(frames: list[dict[str, Any]]) -> tuple[bool, float | None]:
    ratios: list[float] = []
    ankle_spreads: list[float] = []
    for frame in frames:
        pose = frame.get("pose")
        kp = pose.get("keypoints") if pose else []
        shoulder, hip = _midpoint(kp, 5, 6), _midpoint(kp, 11, 12)
        if shoulder is None or hip is None:
            continue
        torso_height = math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1])
        if torso_height <= 1:
            continue
        shoulder_width = math.hypot(kp[5]["x"] - kp[6]["x"], kp[5]["y"] - kp[6]["y"])
        hip_width = math.hypot(kp[11]["x"] - kp[12]["x"], kp[11]["y"] - kp[12]["y"])
        ratios.append((shoulder_width + hip_width) / 2 / torso_height)
        if _visible(kp, 15) and _visible(kp, 16):
            ankle_spreads.append(abs(kp[15]["x"] - kp[16]["x"]) / torso_height)
    ratio = _median(ratios)
    ankle_spread = _median(ankle_spreads)
    return ratio is not None and ratio < 0.42 and (ankle_spread is None or ankle_spread < 0.75), ratio


def _bottoms_crop_feet(frames: list[dict[str, Any]], repetitions: list[dict[str, Any]], height: int) -> bool:
    by_index = {int(frame["frame_index"]): frame for frame in frames}
    cropped = 0
    for repetition in repetitions:
        pose = by_index.get(int(repetition["bottom_frame"]), {}).get("pose")
        keypoints = pose.get("keypoints") if pose else []
        ankles = [float(keypoints[index]["y"]) for index in (15, 16) if _visible(keypoints, index)]
        cropped += bool(ankles and min(ankles) >= height * 0.97)
    return cropped >= math.ceil(len(repetitions) / 2)


def _multiple_people_dominate(frames: list[dict[str, Any]]) -> bool:
    visible = [frame for frame in frames if frame.get("pose")]
    if not visible:
        return False
    multiple = [frame["pose"].get("competing_person_count", 1) > 1 for frame in visible]
    fraction = sum(multiple) / len(multiple)
    edge = max(1, len(multiple) // 3)
    return fraction >= 0.8 or (
        fraction >= 0.4
        and sum(multiple[:edge]) / edge >= 0.2
        and sum(multiple[-edge:]) / edge >= 0.2
    )


def _ankle_vertical_excursion(frames: list[dict[str, Any]]) -> float:
    ankle_y: list[float] = []
    body_heights: list[float] = []
    for frame in frames:
        pose = frame.get("pose")
        kp = pose.get("keypoints") if pose else []
        shoulder, ankle = _midpoint(kp, 5, 6), _midpoint(kp, 15, 16)
        if shoulder is None or ankle is None or ankle[1] - shoulder[1] <= 30:
            continue
        ankle_y.append(ankle[1])
        body_heights.append(ankle[1] - shoulder[1])
    scale = _median(body_heights) or 1
    return ((_percentile(ankle_y, 0.9) or 0) - (_percentile(ankle_y, 0.1) or 0)) / scale


def analyze_squat_sequence(frames: list[dict[str, Any]], fps: float, width: int, height: int) -> dict[str, Any]:
    side = _preferred_side(frames)
    metrics = [item for frame in frames if (item := _frame_metric(frame, side)) is not None]
    coverage = len(metrics) / max(len(frames), 1)
    span = metrics[-1]["time_s"] - metrics[0]["time_s"] if len(metrics) >= 2 else 0
    if len(metrics) < 20 or span < 1.5:
        return _insufficient(frames, fps, coverage, len(metrics), "没有连续看清完整身体", "请固定手机，从侧面完整拍到肩、髋、膝和双脚。")
    if _ankle_vertical_excursion(frames) > 0.35:
        return _insufficient(frames, fps, coverage, len(metrics), "双脚没有稳定留在同一地面", "这段更像跳跃、上台阶或明显运镜；请只保留双脚在同一地面完成的深蹲。")
    if _multiple_people_dominate(frames):
        return _insufficient(frames, fps, coverage, len(metrics), "画面里持续有多人，无法确认分析对象", "请只保留一名练习者，或裁剪画面后重新上传。")

    side_view, torso_ratio = _camera_view(frames)
    repetitions = _detect_repetitions(metrics) if side_view else _detect_front_repetitions(metrics)
    if not repetitions:
        focus = min(metrics, key=lambda item: item["knee_angle_deg"])["frame_index"]
        return _insufficient(
            frames, fps, coverage, len(metrics), "没有识别到一次完整下蹲和站起",
            "请从站直开始，完成至少 2 次连续深蹲，再回到站直姿势。", focus_frame=focus,
        )

    feet_cropped = side_view and _bottoms_crop_feet(frames, repetitions, height)
    complete = [rep for rep in repetitions if rep["complete"]]
    incomplete = [rep for rep in repetitions if not rep["complete"]]
    bottom_angles = [float(rep["bottom_knee_angle_deg"]) for rep in repetitions]
    bottom_depths = [float(rep["bottom_hip_relative_knee_body_heights"]) for rep in repetitions]
    bottom_trunks = [float(rep["bottom_trunk_lean_deg"]) for rep in repetitions]
    durations = [float(rep["duration_s"]) for rep in repetitions]
    duration_center = _median(durations) or 0
    duration_variation = (_median([abs(value - duration_center) for value in durations]) or 0) / duration_center if duration_center else 0

    if feet_cropped:
        finding = {
            "code": "FEET_CROPPED_AT_BOTTOM",
            "title": "蹲到底时，脚部没有拍完整",
            "observation": f"系统识别到 {len(repetitions)} 次深蹲，但多数最低点画面里，脚踝已经贴近或超出画面底边。",
            "meaning": "本组已计数，测量膝角和深度还需要看清脚踝。",
            "cue": "下一组把手机再放远一点，让最低点时双脚下方仍留出一小段地面。",
        }
        evidence_rep = repetitions[0]
    elif not side_view:
        finding = {
            "code": "CAPTURE_NOT_SIDE_VIEW",
            "title": "这个拍摄角度只能可靠计算次数",
            "observation": f"系统识别到 {len(repetitions)} 次深蹲，但画面更接近正面或斜前方。",
            "meaning": "次数可以参考，但膝盖角度、下蹲深度和上身前倾可能不准确。",
            "cue": "下一组把手机固定在身体正侧面，与髋部大致同高。",
        }
        evidence_rep = repetitions[0]
    elif incomplete:
        finding = {
            "code": "DEPTH_INCOMPLETE",
            "title": "有几次没有蹲到判定深度",
            "observation": f"系统识别到 {len(repetitions)} 次深蹲，其中 {len(complete)} 次达到本次判定深度。",
            "meaning": "本项同时看最低点的膝角与髋部相对膝盖的高度。",
            "cue": "下一组先放慢下降，在自己可控制的范围内让髋部更接近膝部高度，再稳定站起。",
        }
        evidence_rep = max(incomplete, key=lambda rep: float(rep["bottom_knee_angle_deg"]))
    elif (_median(bottom_trunks) or 0) > 50:
        finding = {
            "code": "TRUNK_LEAN_VISIBLE",
            "title": "蹲到最低点时，上身前倾较多",
            "observation": f"每次蹲到最低点时，上身前倾的中间值约为 {_median(bottom_trunks):.0f}°。",
            "meaning": "深蹲方式、负重位置和身体比例都会影响前倾角度。这里提醒的是视频里反复出现的动作。",
            "cue": "下一组从侧面看站起这段，留意胸口和髋部怎样一起上升。",
        }
        evidence_rep = max(repetitions, key=lambda rep: float(rep["bottom_trunk_lean_deg"]))
    else:
        finding = {
            "code": "COMPLETE_SET",
            "title": "这组深蹲每次都蹲得比较完整",
            "observation": f"系统识别到 {len(repetitions)} 次深蹲，其中 {len(complete)} 次达到本次判定深度。",
            "meaning": "每次都能看到完整的下蹲和站起，最低点时髋部与膝盖的高度关系也比较稳定。",
            "cue": "下一组保持相同机位和负重，继续维持现在的动作幅度与节奏。",
        }
        evidence_rep = repetitions[len(repetitions) // 2]

    radius = max(3, round(fps * 0.55))
    finding["evidence_range"] = {
        "start_frame": max(0, evidence_rep["bottom_frame"] - radius),
        "end_frame": evidence_rep["bottom_frame"] + radius,
        "focus_frame": evidence_rep["bottom_frame"],
        "side": side,
    }
    return {
        "status": "AVAILABLE" if side_view and not feet_cropped else "LIMITED",
        "pose_coverage": round(coverage, 3),
        "usable_pose_frames": len(metrics),
        "camera_view": "side" if side_view else "front_or_diagonal",
        "camera_view_label": "侧面（脚部贴边）" if feet_cropped else "侧面" if side_view else "非标准侧面",
        "preferred_side": side,
        "torso_width_ratio": round(torso_ratio, 3) if torso_ratio is not None else None,
        "repetitions": ([{**rep, "complete": False, "depth_label": "脚部没拍完整，只计次数"} for rep in repetitions] if feet_cropped else repetitions),
        "metrics": ({
            "rep_count": len(repetitions),
            "complete_rep_count": len(complete),
            "completion_rate_pct": round(len(complete) / len(repetitions) * 100),
            "bottom_knee_angle_deg_median": round(_median(bottom_angles) or 0, 1),
            "bottom_hip_relative_knee_pct_median": round((_median(bottom_depths) or 0) * 100, 1),
            "bottom_trunk_lean_deg_median": round(_median(bottom_trunks) or 0, 1),
            "average_rep_duration_s": round(sum(durations) / len(durations), 2),
            "tempo_variation_pct": round(duration_variation * 100),
        } if side_view and not feet_cropped else {
            "rep_count": len(repetitions),
            "average_rep_duration_s": round(sum(durations) / len(durations), 2),
            "tempo_variation_pct": round(duration_variation * 100),
        }),
        "primary_finding": finding,
        "limitations": [
            "深蹲次数和最低点根据视频中的人体骨架估算，可能存在少量误差。",
            "下蹲深度只根据侧面画面中的髋部、膝盖位置和膝盖角度判断。",
            "当前骨架没有脚跟和脚尖位置，因此不能判断脚跟是否抬起。",
            "正面拍摄可以计算次数，但不能可靠判断膝盖内扣或左右差异。",
        ],
    }


def _insufficient(
    frames: list[dict[str, Any]], fps: float, coverage: float, usable: int,
    title: str, cue: str, *, focus_frame: int | None = None,
) -> dict[str, Any]:
    if focus_frame is None:
        visible = [frame for frame in frames if frame.get("pose")]
        best = max(visible, key=lambda frame: frame["pose"].get("metrics", {}).get("visible_keypoints", 0), default=None)
        focus_frame = int(best["frame_index"]) if best else None
    evidence = None
    if focus_frame is not None:
        radius = max(3, round(fps * 0.5))
        evidence = {"start_frame": max(0, focus_frame - radius), "end_frame": focus_frame + radius, "focus_frame": focus_frame, "side": None}
    return {
        "status": "INSUFFICIENT",
        "pose_coverage": round(coverage, 3),
        "usable_pose_frames": usable,
        "camera_view": "unknown",
        "camera_view_label": "无法确认",
        "repetitions": [],
        "metrics": {},
        "primary_finding": {
            "code": "INSUFFICIENT_VIDEO", "title": title,
            "observation": "系统没有连续看清完整的下蹲和站起。",
            "meaning": "目前看到的画面太零散，不能可靠计算次数或判断动作。",
            "cue": cue, "evidence_range": evidence,
        },
        "limitations": ["连续可用的侧面全身画面不足。"],
    }
