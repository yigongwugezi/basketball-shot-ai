from __future__ import annotations

import math
import statistics
from typing import Any


LEFT = {"shoulder": 5, "hip": 11, "knee": 13, "ankle": 15}
RIGHT = {"shoulder": 6, "hip": 12, "knee": 14, "ankle": 16}


def _visible(kp: list[dict[str, float]], index: int, threshold: float = 0.25) -> bool:
    return index < len(kp) and float(kp[index].get("confidence", 0)) >= threshold


def _point(kp: list[dict[str, float]], index: int) -> tuple[float, float]:
    return float(kp[index]["x"]), float(kp[index]["y"])


def _midpoint(kp: list[dict[str, float]], a: int, b: int) -> tuple[float, float] | None:
    if not (_visible(kp, a) and _visible(kp, b)):
        return None
    return ((_point(kp, a)[0] + _point(kp, b)[0]) / 2, (_point(kp, a)[1] + _point(kp, b)[1]) / 2)


def _angle(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float | None:
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    denominator = math.hypot(*ab) * math.hypot(*cb)
    if denominator <= 1e-6:
        return None
    cosine = max(-1.0, min(1.0, (ab[0] * cb[0] + ab[1] * cb[1]) / denominator))
    return math.degrees(math.acos(cosine))


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _frame_metrics(frame: dict[str, Any]) -> dict[str, Any] | None:
    pose = frame.get("pose")
    if not pose:
        return None
    kp = pose.get("keypoints") or []
    shoulder = _midpoint(kp, 5, 6)
    hip = _midpoint(kp, 11, 12)
    if shoulder is None or hip is None:
        return None

    ankle_points = [_point(kp, index) for index in (15, 16) if _visible(kp, index)]
    body_height = max((point[1] for point in ankle_points), default=hip[1]) - shoulder[1]
    if body_height <= 20:
        return None

    result: dict[str, Any] = {
        "frame_index": int(frame["frame_index"]),
        "time_s": float(frame["time_s"]),
        "body_height": body_height,
        "shoulder_x": shoulder[0],
        "shoulder_y": shoulder[1],
        "hip_x": hip[0],
        "hip_y": hip[1],
        "torso_lean_signed_deg": math.degrees(math.atan2(shoulder[0] - hip[0], max(hip[1] - shoulder[1], 1e-6))),
    }
    if ankle_points:
        result["hip_height_above_feet"] = (max(item[1] for item in ankle_points) - hip[1]) / body_height
    if _visible(kp, 0):
        result["nose_x"] = _point(kp, 0)[0]
    for side, joints in (("left", LEFT), ("right", RIGHT)):
        if _visible(kp, joints["ankle"]):
            ankle = _point(kp, joints["ankle"])
            result[f"{side}_ankle_x"] = ankle[0]
            result[f"{side}_ankle_y"] = ankle[1]
            result[f"{side}_leg_extension"] = (ankle[1] - hip[1]) / body_height
        if all(_visible(kp, joints[name]) for name in ("hip", "knee", "ankle")):
            knee_angle = _angle(_point(kp, joints["hip"]), _point(kp, joints["knee"]), _point(kp, joints["ankle"]))
            if knee_angle is not None:
                result[f"{side}_knee_angle"] = knee_angle
    return result


def _movement_direction(metrics: list[dict[str, Any]]) -> int:
    if len(metrics) < 2:
        return 1
    delta = metrics[-1]["hip_x"] - metrics[0]["hip_x"]
    body_height = _median([item["body_height"] for item in metrics]) or 1
    if abs(delta) > body_height * 0.08:
        return 1 if delta > 0 else -1
    head_offsets: list[float] = []
    for item in metrics:
        if item.get("nose_x") is not None:
            head_offsets.append(item["nose_x"] - item["shoulder_x"])
    if not head_offsets:
        head_offsets = [item["shoulder_x"] - item["hip_x"] for item in metrics]
    return 1 if (_median(head_offsets) or 0) >= 0 else -1


def _direction_change_frames(metrics: list[dict[str, Any]]) -> list[int]:
    body_height = _median([item["body_height"] for item in metrics]) or 1
    blocks: list[tuple[float, float, int]] = []
    start = metrics[0]["time_s"]
    while start <= metrics[-1]["time_s"]:
        block = [item for item in metrics if start <= item["time_s"] < start + 0.4]
        if block:
            blocks.append((start, (_median([item["hip_x"] for item in block]) or 0) / body_height, block[len(block) // 2]["frame_index"]))
        start += 0.4
    directions = [
        (1 if current[1] - previous[1] > 0.12 else -1 if current[1] - previous[1] < -0.12 else 0, current[2])
        for previous, current in zip(blocks, blocks[1:])
    ]
    runs: list[list[tuple[int, int]]] = []
    for direction, frame_index in directions:
        if not direction:
            continue
        if not runs or direction != runs[-1][-1][0]:
            runs.append([])
        runs[-1].append((direction, frame_index))
    sustained = [run for run in runs if len(run) >= 3]
    return [run[0][1] for previous, run in zip(sustained, sustained[1:]) if run[0][0] != previous[0][0]]


def _contact_events(metrics: list[dict[str, Any]], direction: int) -> list[dict[str, Any]]:
    if len(metrics) < 5:
        return []
    candidates: list[dict[str, Any]] = []
    sample_interval = _median([
        metrics[index]["time_s"] - metrics[index - 1]["time_s"]
        for index in range(1, len(metrics))
        if metrics[index]["time_s"] > metrics[index - 1]["time_s"]
    ]) or 0.05
    min_same_side_gap = max(3, round(0.34 / sample_interval))

    for side in ("left", "right"):
        raw_scores: list[float | None] = []
        for item in metrics:
            ankle_x = item.get(f"{side}_ankle_x")
            extension = item.get(f"{side}_leg_extension")
            if ankle_x is None or extension is None:
                raw_scores.append(None)
                continue
            forward_reach = direction * (ankle_x - item["hip_x"]) / item["body_height"]
            raw_scores.append(forward_reach + 0.25 * extension)
        scores = [
            _median([value for value in raw_scores[max(0, index - 1):index + 2] if value is not None])
            for index in range(len(raw_scores))
        ]
        last_index = -min_same_side_gap
        for index in range(2, len(metrics) - 2):
            current = scores[index]
            previous = scores[index - 1]
            following = scores[index + 1]
            if current is None or previous is None or following is None:
                continue
            ankle_x = metrics[index].get(f"{side}_ankle_x")
            forward_reach = (
                direction * (ankle_x - metrics[index]["hip_x"]) / metrics[index]["body_height"]
                if ankle_x is not None else None
            )
            wider_neighbors = [scores[index - 2], scores[index + 2]]
            if any(value is None for value in wider_neighbors):
                continue
            prominence = current - min(previous, following, *wider_neighbors)
            if current >= previous and current > following and prominence >= 0.004 and (forward_reach or 0) > 0.10:
                event = {
                    "side": side,
                    "metric_index": index,
                    "frame_index": metrics[index]["frame_index"],
                    "time_s": metrics[index]["time_s"],
                    "prominence": prominence,
                    "score": current,
                }
                if index - last_index < min_same_side_gap and candidates and candidates[-1]["side"] == side:
                    if current > candidates[-1]["score"]:
                        candidates[-1] = event
                        last_index = index
                    continue
                candidates.append(event)
                last_index = index

    candidates.sort(key=lambda item: item["time_s"])
    filtered: list[dict[str, Any]] = []
    for event in candidates:
        if filtered and event["time_s"] - filtered[-1]["time_s"] < 0.20:
            if event["score"] > filtered[-1]["score"]:
                filtered[-1] = event
            continue
        filtered.append(event)
    return filtered


def _single_side_stride_cadence(
    events: list[dict[str, Any]], metrics: list[dict[str, Any]]
) -> dict[str, Any] | None:
    both_ankles_visible = sum(
        item.get("left_ankle_x") is not None and item.get("right_ankle_x") is not None
        for item in metrics
    ) / max(len(metrics), 1)
    if both_ankles_visible < 0.8:
        return None
    dominant = max(("left", "right"), key=lambda side: sum(event["side"] == side for event in events))
    side_events = [event for event in events if event["side"] == dominant]
    if len(side_events) < 6 or len(side_events) / len(events) < 0.75:
        return None
    intervals = [
        current["time_s"] - previous["time_s"]
        for previous, current in zip(side_events, side_events[1:])
    ]
    center = _median(intervals)
    if center is None:
        return None
    stable = [value for value in intervals if center * 0.75 <= value <= center * 1.25]
    center = _median(stable)
    variation = _median([abs(value - center) for value in stable]) / center if center and stable else None
    cadence = 120 / center if center else None
    if len(stable) < 4 or len(stable) / len(intervals) < 0.7 or variation is None or variation > 0.08:
        return None
    if cadence is None or not 80 <= cadence <= 220:
        return None
    return {
        "side": dominant,
        "stride_interval_s": center,
        "cadence_spm": cadence,
        "variation": variation,
        "events": side_events,
    }


def _recover_alternate_contacts(
    events: list[dict[str, Any]], metrics: list[dict[str, Any]], direction: int, stride: dict[str, Any]
) -> list[dict[str, Any]]:
    other_side = "right" if stride["side"] == "left" else "left"
    recovered: list[dict[str, Any]] = []
    for previous, current in zip(stride["events"], stride["events"][1:]):
        midpoint = (previous["time_s"] + current["time_s"]) / 2
        window = (current["time_s"] - previous["time_s"]) * 0.18
        if any(abs(event["time_s"] - midpoint) <= 0.20 for event in events):
            continue
        candidates: list[tuple[float, float, int, dict[str, Any]]] = []
        for index, item in enumerate(metrics):
            if abs(item["time_s"] - midpoint) > window:
                continue
            ankle_x = item.get(f"{other_side}_ankle_x")
            extension = item.get(f"{other_side}_leg_extension")
            if ankle_x is None or extension is None:
                continue
            reach = direction * (ankle_x - item["hip_x"]) / item["body_height"]
            candidates.append((reach + 0.25 * extension, reach, index, item))
        if not candidates:
            continue
        score, reach, index, item = max(candidates)
        if reach < 0.05:
            continue
        recovered.append({
            "side": other_side,
            "metric_index": index,
            "frame_index": item["frame_index"],
            "time_s": item["time_s"],
            "prominence": None,
            "score": score,
            "recovered_from_stride": True,
        })
    return recovered if len(recovered) >= 4 else []


def analyze_running_sequence(frames: list[dict[str, Any]], fps: float, width: int, height: int) -> dict[str, Any]:
    metrics = [item for frame in frames if (item := _frame_metrics(frame)) is not None]
    pose_coverage = len(metrics) / max(len(frames), 1)
    observed_span = metrics[-1]["time_s"] - metrics[0]["time_s"] if len(metrics) >= 2 else 0
    if len(metrics) < 20 or observed_span < 1.2:
        visible_frames = [frame for frame in frames if frame.get("pose")]
        focus_frame = max(
            visible_frames,
            key=lambda frame: frame["pose"].get("metrics", {}).get("visible_keypoints", 0),
            default=None,
        )
        return _insufficient(
            "没有连续看清跑者全身",
            "请固定手机，从侧面完整拍到头、髋、膝和双脚，避免跑者长时间出画。",
            pose_coverage,
            len(metrics),
            focus_frame=int(focus_frame["frame_index"]) if focus_frame else None,
            fps=fps,
        )

    pose_frames = [frame for frame in frames if frame.get("pose")]
    competing_frames = [
        frame for frame in pose_frames
        if int(frame["pose"].get("competing_person_count", 1)) > 1
    ]
    if len(competing_frames) / max(len(pose_frames), 1) >= 0.15:
        return _insufficient(
            "画面里有多名接近镜头的跑者",
            "请裁出只有一名跑者的连续片段，避免系统在不同人之间切换。",
            pose_coverage,
            len(metrics),
            focus_frame=int(competing_frames[len(competing_frames) // 2]["frame_index"]),
            fps=fps,
        )

    direction = _movement_direction(metrics)
    events = _contact_events(metrics, direction)
    for event in events:
        item = metrics[event["metric_index"]]
        side = event["side"]
        ankle_x = item.get(f"{side}_ankle_x")
        if ankle_x is not None:
            event["foot_ahead_body_heights"] = direction * (ankle_x - item["hip_x"]) / item["body_height"]
        event["knee_angle_deg"] = item.get(f"{side}_knee_angle")

    if len(events) < 4:
        ankle_frames = 0
        pose_frames = 0
        for frame in frames:
            pose = frame.get("pose")
            if pose:
                pose_frames += 1
            kp = pose.get("keypoints") if pose else []
            if any(_visible(kp, index) for index in (15, 16)):
                ankle_frames += 1
        ankles_missing = ankle_frames / max(pose_frames, 1) < 0.55
        focus_frame = metrics[len(metrics) // 2]["frame_index"] if metrics else None
        return _insufficient(
            "双脚没有一直留在画面里" if ankles_missing else "没有看清足够多次落脚",
            (
                "请把镜头再放远一点，确保每一步都能完整看到鞋底和地面。"
                if ankles_missing else
                "请至少拍清 4 次落脚；侧面拍摄并让双脚始终留在画面内。"
            ),
            pose_coverage,
            len(metrics),
            events,
            focus_frame=focus_frame,
            fps=fps,
        )

    perspective_recovery = False
    side_counts = {
        side: sum(event["side"] == side for event in events)
        for side in ("left", "right")
    }
    side_switch_rate = sum(
        current["side"] != previous["side"]
        for previous, current in zip(events, events[1:])
    ) / max(len(events) - 1, 1)
    if min(side_counts.values()) < 2 or side_switch_rate < 0.4:
        stride = _single_side_stride_cadence(events, metrics)
        if stride:
            recovered = _recover_alternate_contacts(events, metrics, direction, stride)
            if recovered:
                events = sorted([*events, *recovered], key=lambda item: item["time_s"])
                for event in recovered:
                    item = metrics[event["metric_index"]]
                    side = event["side"]
                    ankle_x = item.get(f"{side}_ankle_x")
                    if ankle_x is not None:
                        event["foot_ahead_body_heights"] = direction * (ankle_x - item["hip_x"]) / item["body_height"]
                    event["knee_angle_deg"] = item.get(f"{side}_knee_angle")
                side_counts = {
                    side: sum(event["side"] == side for event in events)
                    for side in ("left", "right")
                }
                side_switch_rate = sum(
                    current["side"] != previous["side"]
                    for previous, current in zip(events, events[1:])
                ) / max(len(events) - 1, 1)
                perspective_recovery = min(side_counts.values()) >= 2 and side_switch_rate >= 0.4
            if not perspective_recovery:
                focus_frame = stride["events"][len(stride["events"]) // 2]["frame_index"]
                radius = max(2, round(fps * 1.5))
                return {
                    "status": "LIMITED",
                    "pose_coverage": round(pose_coverage, 3),
                    "usable_pose_frames": len(metrics),
                    "camera_view": "unknown",
                    "camera_view_label": "无法确认",
                    "movement_direction": "right" if direction > 0 else "left",
                    "contact_events": [{key: value for key, value in event.items() if key != "metric_index"} for event in events],
                    "metrics": {
                        "cadence_spm": round(stride["cadence_spm"], 1),
                        "cadence_reliability": "single_side_stride",
                        "cadence_interval_variation": round(stride["variation"], 3),
                    },
                    "primary_finding": {
                        "code": "SINGLE_SIDE_STRIDE_CADENCE",
                        "title": f"这段跑步的步频约为 {stride['cadence_spm']:.0f} 步/分钟",
                        "observation": (
                            f"系统找到了一组每隔约 {stride['stride_interval_s']:.2f} 秒重复的完整步幅，"
                            "并按一个步幅包含两步估算整体步频。"
                        ),
                        "meaning": "步频可以参考，但另一侧的落脚没有被稳定识别，所以这次不比较左右腿。",
                        "cue": "如果想比较左右腿，请从跑步机正侧面拍摄，并让两只脚全程留在画面里。",
                        "evidence_range": {
                            "start_frame": max(0, focus_frame - radius),
                            "end_frame": focus_frame + radius,
                            "focus_frame": focus_frame,
                            "side": None,
                        },
                    },
                    "limitations": [
                        "本次步频可以参考。",
                        "另一侧的落脚没有被稳定识别，因此不比较左右腿。",
                    ],
                }
        if not perspective_recovery:
            return _insufficient(
                "系统没有一直分清左脚和右脚",
                "请只保留连续跑步片段，并从身体正侧面完整拍到双脚。",
                pose_coverage,
                len(metrics),
                events,
                focus_frame=events[len(events) // 2]["frame_index"],
                fps=fps,
                observation="每一帧都能画出骨架，但连续播放时，有几次左右脚被认反了。",
                meaning="因此这次不能可靠计算步频，也不能比较左右腿。",
                limitation="左右脚有几次被认反了，这次不提供左右腿分析。",
                evidence_radius_s=1.5,
            )

    torso_ratios: list[float] = []
    torso_ratio_frames: list[tuple[float, int]] = []
    for frame in frames:
        pose = frame.get("pose")
        if not pose:
            continue
        kp = pose.get("keypoints") or []
        shoulder = _midpoint(kp, 5, 6)
        hip = _midpoint(kp, 11, 12)
        if shoulder is None or hip is None:
            continue
        torso_height = math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1])
        if torso_height > 1:
            shoulder_width = math.hypot(kp[5]["x"] - kp[6]["x"], kp[5]["y"] - kp[6]["y"])
            hip_width = math.hypot(kp[11]["x"] - kp[12]["x"], kp[11]["y"] - kp[12]["y"])
            ratio = (shoulder_width + hip_width) / 2 / torso_height
            torso_ratios.append(ratio)
            torso_ratio_frames.append((ratio, int(frame["frame_index"])))
    torso_ratio = _median(torso_ratios)
    side_view = torso_ratio is not None and torso_ratio < 0.38 and not perspective_recovery
    mixed_view = side_view and sum(value >= 0.38 for value in torso_ratios) / max(len(torso_ratios), 1) > 0.25

    step_intervals = [
        events[index]["time_s"] - events[index - 1]["time_s"]
        for index in range(1, len(events))
        if events[index]["time_s"] > events[index - 1]["time_s"]
    ]
    median_interval = _median(step_intervals)
    cadence_intervals = [
        value for value in step_intervals
        if median_interval is not None and median_interval * 0.55 <= value <= median_interval * 1.6
    ]
    cadence_interval = _median(cadence_intervals)
    cadence = 60 / cadence_interval if cadence_interval else None
    cadence_variation = (
        _median([abs(value - cadence_interval) for value in cadence_intervals]) / cadence_interval
        if cadence_interval and cadence_intervals else None
    )
    foot_reach = [float(event["foot_ahead_body_heights"]) for event in events if event.get("foot_ahead_body_heights") is not None]
    contact_knees = [float(event["knee_angle_deg"]) for event in events if event.get("knee_angle_deg") is not None]
    forward_lean = [direction * float(item["torso_lean_signed_deg"]) for item in metrics]
    hip_height_above_feet = [
        float(item["hip_height_above_feet"])
        for item in metrics if item.get("hip_height_above_feet") is not None
    ]
    vertical_oscillation = (
        (_percentile(hip_height_above_feet, 0.9) or 0)
        - (_percentile(hip_height_above_feet, 0.1) or 0)
    )

    side_knees: dict[str, list[float]] = {"left": [], "right": []}
    for event in events:
        if event.get("knee_angle_deg") is not None:
            side_knees[event["side"]].append(float(event["knee_angle_deg"]))
    left_knee = _median(side_knees["left"])
    right_knee = _median(side_knees["right"])
    knee_difference = abs(left_knee - right_knee) if left_knee is not None and right_knee is not None else None

    summary_metrics = {
        "contact_count": len(events),
        "cadence_spm": round(cadence, 1) if cadence is not None else None,
        "cadence_reliability": (
            "timebase_suspect" if cadence is not None and cadence < 60 else
            "variable" if (
                cadence_variation is not None and cadence_variation > 0.12
                or len(cadence_intervals) < len(step_intervals)
            ) else "stable"
        ),
        "cadence_interval_variation": round(cadence_variation, 3) if cadence_variation is not None else None,
        "foot_ahead_body_heights_median": round(_median(foot_reach), 3) if foot_reach else None,
        "contact_knee_angle_deg_median": round(_median(contact_knees), 1) if contact_knees else None,
        "contact_knee_angle_range_deg": round(
            (_percentile(contact_knees, 0.9) or 0) - (_percentile(contact_knees, 0.1) or 0), 1
        ) if contact_knees else None,
        "left_contact_knee_angle_deg": round(left_knee, 1) if left_knee is not None else None,
        "right_contact_knee_angle_deg": round(right_knee, 1) if right_knee is not None else None,
        "left_right_knee_difference_deg": round(knee_difference, 1) if knee_difference is not None else None,
        "forward_trunk_lean_deg_median": round(_median(forward_lean), 1),
        "trunk_lean_range_deg": round((_percentile(forward_lean, 0.9) or 0) - (_percentile(forward_lean, 0.1) or 0), 1),
        "vertical_oscillation_body_heights": round(vertical_oscillation, 3),
        "cadence_interval_coverage": round(len(cadence_intervals) / max(len(step_intervals), 1), 2),
    }

    direction_changes = _direction_change_frames(metrics)
    if len(direction_changes) >= 2:
        focus_frame = direction_changes[0]
        radius = max(2, round(fps * 0.5))
        return {
            "status": "LIMITED",
            "pose_coverage": round(pose_coverage, 3),
            "usable_pose_frames": len(metrics),
            "camera_view": "side" if side_view else "front_or_diagonal",
            "camera_view_label": "侧面" if side_view else "非标准侧面",
            "movement_direction": "mixed",
            "contact_events": [],
            "metrics": {},
            "primary_finding": {
                "code": "MULTIPLE_DIRECTION_CHANGES",
                "title": "这段视频里有多次掉头",
                "observation": "跑者至少两次改变方向。",
                "meaning": "选取中间匀速直跑的一段来比较落脚。",
                "cue": "从跑稳开始截取，到减速前结束。",
                "evidence_range": {
                    "start_frame": max(0, focus_frame - radius),
                    "end_frame": focus_frame + radius,
                    "focus_frame": focus_frame,
                    "side": None,
                },
            },
            "limitations": ["这次没有把掉头前后的动作合在一起分析。"],
        }

    if mixed_view:
        for key in (
            "foot_ahead_body_heights_median",
            "contact_knee_angle_deg_median",
            "contact_knee_angle_range_deg",
            "left_contact_knee_angle_deg",
            "right_contact_knee_angle_deg",
            "left_right_knee_difference_deg",
            "forward_trunk_lean_deg_median",
            "trunk_lean_range_deg",
            "vertical_oscillation_body_heights",
        ):
            summary_metrics[key] = None
        finding = {
            "code": "CAMERA_VIEW_CHANGES",
            "title": "跑动过程中，身体朝向变化太多",
            "observation": "有些画面接近侧面，但不少画面已经转成正面或斜面。",
            "meaning": "拍摄角度不断变化时，前后测到的关节角度不能直接放在一起比较。",
            "cue": "请裁出身体朝向基本不变的一段，并尽量从正侧面拍摄。",
        }
    elif not side_view:
        finding = {
            "code": "CAPTURE_NOT_SIDE_VIEW",
            "title": "这个拍摄角度不适合分析侧面跑姿",
            "observation": "画面更接近斜前方或斜后方，不是跑者的正侧面。",
            "meaning": "步频仍可参考，但落脚位置、膝盖角度和上身前倾可能不准确。",
            "cue": "下一次把手机固定在跑道侧面，与跑者腰部大致同高。",
        }
    else:
        finding = _choose_finding(summary_metrics)

    if mixed_view:
        view_change_frame = max(torso_ratio_frames)[1]
        evidence_event = min(events, key=lambda item: abs(item["frame_index"] - view_change_frame))
    else:
        evidence_event = _evidence_event(finding["code"], events, metrics)
    evidence_radius = max(2, round(fps * 0.16))
    finding["evidence_range"] = {
        "start_frame": max(0, evidence_event["frame_index"] - evidence_radius),
        "end_frame": evidence_event["frame_index"] + evidence_radius,
        "focus_frame": evidence_event["frame_index"],
        "side": evidence_event["side"],
    }
    return {
        "status": "AVAILABLE" if side_view and not mixed_view and summary_metrics["cadence_reliability"] != "timebase_suspect" else "LIMITED",
        "pose_coverage": round(pose_coverage, 3),
        "usable_pose_frames": len(metrics),
        "camera_view": "mixed" if mixed_view else "side" if side_view else "front_or_diagonal",
        "camera_view_label": "朝向变化" if mixed_view else "侧面" if side_view else "非标准侧面",
        "movement_direction": "right" if direction > 0 else "left",
        "contact_events": [{key: value for key, value in event.items() if key != "metric_index"} for event in events],
        "metrics": summary_metrics,
        "primary_finding": finding,
        "limitations": [
            "落脚时刻根据脚踝运动估算，可能与脚真正接触地面的时刻有少量误差。",
            "角度和距离来自单个机位，只用于动作观察。",
            "步频按照视频播放时间计算；慢放、加速或抽帧会影响结果。",
            "双腿在侧面重叠时，系统可能认反左右脚，因此暂不判断左右腿是否对称。",
        ],
    }


def _choose_finding(metrics: dict[str, Any]) -> dict[str, Any]:
    if metrics.get("cadence_reliability") == "timebase_suspect":
        return {
            "code": "CADENCE_TIMEBASE_SUSPECT",
            "title": "这段视频可能经过慢放或变速",
            "observation": f"按视频时间计算的步频只有 {metrics['cadence_spm']} 步/分钟，与画面里的跑动速度不一致。",
            "meaning": "视频可能被慢放，也可能漏掉了部分落脚，所以这次的步频不能作为可靠结果。",
            "cue": "请上传未变速的原视频，并保持双脚全程清楚可见。",
        }
    foot_reach = metrics.get("foot_ahead_body_heights_median")
    oscillation = metrics.get("vertical_oscillation_body_heights")
    trunk_range = metrics.get("trunk_lean_range_deg")
    if foot_reach is not None and foot_reach > 0.30:
        return {
            "code": "FOOT_LANDS_AHEAD",
            "title": "脚落在身体前方较远的位置",
            "observation": f"系统估计，落脚时脚踝到骨盆前方的距离约为画面中身体高度的 {foot_reach * 100:.0f}%。",
            "meaning": "从正侧面回看落脚时脚踝和骨盆的相对位置。",
            "cue": "保持同一速度再拍一段正侧面视频；如果多段都这样，再试着让脚落得更接近身体下方。",
        }
    if oscillation is not None and oscillation > 0.14:
        return {
            "code": "VERTICAL_OSCILLATION_VISIBLE",
            "title": "身体上下起伏比较明显",
            "observation": f"跑动时，骨盆上下移动的范围约为画面中身体高度的 {oscillation * 100:.0f}%。",
            "meaning": "从画面上看，身体每一步向上和向下的幅度比较大。",
            "cue": "下一次保持速度，想象头顶沿一条较平的线向前移动。",
        }
    if trunk_range is not None and trunk_range > 12:
        return {
            "code": "TRUNK_LEAN_VARIES",
            "title": "跑动时上身前后摆动较多",
            "observation": f"这段跑步中，上身前后倾斜的主要变化范围约为 {trunk_range:.0f}°。",
            "meaning": "上身会随着每一步明显前后摆动，可以回看落脚前后的变化。",
            "cue": "下一次放松肩膀，让胸口和骨盆一起稳定向前。",
        }
    return {
        "code": "NO_CLEAR_SINGLE_ISSUE",
        "title": "这段跑步没有发现明显问题",
        "observation": "系统能连续看清主要动作，目前没有一项需要优先提醒。",
        "meaning": "下次用相同速度和机位，方便比较落脚节奏。",
        "cue": "下一次保持现在的自然节奏，再拍一段相同速度的视频用于对照。",
    }


def _evidence_event(code: str, events: list[dict[str, Any]], metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if code == "FOOT_LANDS_AHEAD":
        return max(events, key=lambda item: abs(float(item.get("foot_ahead_body_heights") or 0)))
    if code == "TRUNK_LEAN_VARIES":
        center = _median([float(item["torso_lean_signed_deg"]) for item in metrics]) or 0
        target = max(metrics, key=lambda item: abs(float(item["torso_lean_signed_deg"]) - center))
        return min(events, key=lambda item: abs(item["frame_index"] - target["frame_index"]))
    if code == "VERTICAL_OSCILLATION_VISIBLE":
        candidates = [item for item in metrics if item.get("hip_height_above_feet") is not None]
        target = max(candidates, key=lambda item: float(item["hip_height_above_feet"]), default=metrics[len(metrics) // 2])
        return min(events, key=lambda item: abs(item["frame_index"] - target["frame_index"]))
    return events[len(events) // 2]


def _insufficient(
    title: str,
    cue: str,
    pose_coverage: float,
    usable: int,
    events: list[dict[str, Any]] | None = None,
    *,
    focus_frame: int | None = None,
    fps: float = 30.0,
    observation: str = "系统没有连续看清髋部、膝盖和双脚。",
    meaning: str = "目前看到的画面太零散，不能可靠计算步频或判断落脚动作。",
    limitation: str = "连续可用的全身画面不足。",
    evidence_radius_s: float = 0.5,
) -> dict[str, Any]:
    evidence_range = None
    if focus_frame is not None:
        radius = max(2, round(fps * evidence_radius_s))
        evidence_range = {
            "start_frame": max(0, focus_frame - radius),
            "end_frame": focus_frame + radius,
            "focus_frame": focus_frame,
            "side": None,
        }
    return {
        "status": "INSUFFICIENT",
        "pose_coverage": round(pose_coverage, 3),
        "usable_pose_frames": usable,
        "camera_view": "unknown",
        "camera_view_label": "无法确认",
        "contact_events": events or [],
        "metrics": {},
        "primary_finding": {
            "code": "INSUFFICIENT_VIDEO",
            "title": title,
            "observation": observation,
            "meaning": meaning,
            "cue": cue,
            "evidence_range": evidence_range,
        },
        "limitations": [limitation],
    }
