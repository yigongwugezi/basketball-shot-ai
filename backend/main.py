from __future__ import annotations

import asyncio
import base64
import copy
import gc
import hashlib
import json
import math
import os
import signal
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

try:
    import torch
except ModuleNotFoundError:
    torch = None

from backend.measurement import (
    BallObservationCandidate,
    BallTrackDetection,
    BallTrackEvidence,
    BallTrackFrameEvidence,
    DenseBallFrameObservation,
    DenseBallObservationEvidence,
    pose_release_to_measurement,
    release_fusion_to_measurement,
)
from backend.coach_agent import (
    CoachAgentConfigurationError,
    CoachAgentError,
    coach_agent_status,
    load_local_env,
    request_coach_decision,
)
from backend.p_eye_release_bridge import select_trusted_flight_candidate
from backend.running_analysis import analyze_running_sequence
from backend.squat_analysis import analyze_squat_sequence
from reference_v1.perception import (
    ShooterContinuitySelector,
    _continuity_score_between,
    pose_candidates,
    release_pose_candidate,
)


ROOT = Path(__file__).resolve().parents[1]
load_local_env(ROOT / ".env.local")
STATIC_ROOT = ROOT / "shot-analyzer-prototype"
ANALYSIS_SCHEMA_VERSION = "p-shot-report-2026-09-27.2"
ACTION_MEASUREMENT_VERSION = "single-shot-action-2026-10-15.1"
DIAGNOSTIC_RULESET_VERSION = "single-shot-rules-2026-09-27.2"
COORDINATION_ANALYSIS_VERSION = "coordination_v2.0"
MODEL_PATH = ROOT / "runs" / "detect" / "runs" / "ball_rim_player_smoke" / "weights" / "best.pt"
COCO_MODEL_PATH = ROOT / "yolo11n.pt"
POSE_MODEL_PATH = ROOT / "yolo11n-pose.pt"
DEFAULT_RELEASE_BALL_MODEL_PATH = (
    ROOT / "runs" / "detect" / "release_ball_v2" / "weights" / "best.pt"
)
INFERENCE_DEVICE = os.getenv("YOLO_DEVICE") or (
    "0" if torch is not None and torch.cuda.is_available() else "cpu"
)

FRAME_PLAN = [
    {"key": "setup", "label": "准备", "ratio": 0.14},
    {"key": "dip", "label": "下沉", "ratio": 0.32},
    {"key": "release", "label": "出手", "ratio": 0.50},
    {"key": "follow_through", "label": "随球", "ratio": 0.64},
    {"key": "landing", "label": "落地", "ratio": 0.78},
]

FRAME_KEYS = ["setup", "dip", "release", "follow_through", "landing"]

CLASS_NAMES = ["ball", "rim", "player"]
CLASS_COLORS = {
    "ball": (20, 158, 245),
    "rim": (25, 118, 210),
    "player": (15, 118, 110),
}

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

SKELETON = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

app = FastAPI(title="AI Shot Analyzer")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver", "[::1]"])


@app.middleware("http")
async def local_requests(request, call_next):
    from starlette.responses import JSONResponse

    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin != f"{request.url.scheme}://{request.headers['host']}":
        return JSONResponse({"detail": "请在本地分析页面提交请求"}, status_code=403)
    return await call_next(request)


app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)

custom_model: YOLO | None = None
coco_model: YOLO | None = None
pose_model: YOLO | None = None
running_display_pose_model: Any | None = None
release_ball_model: YOLO | None = None
release_ball_model_path: Path | None = None
dense_observation_cache: dict[str, DenseBallObservationEvidence] = {}
analysis_media_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
analysis_media_lock = Lock()
basketball_analysis_lock = asyncio.Lock()

RELEASE_BALL_WINDOW_RADIUS = 3
RELEASE_BALL_CONFIDENCE = 0.25
BALL_TRACK_COLLECTION_PRE_RELEASE_FRAMES = 3
BALL_TRACK_COLLECTION_POST_RELEASE_SECONDS = 0.5
DENSE_BALL_OBSERVATION_MAX_FRAMES = 180
DENSE_BALL_FULL_SCAN_SECONDS = 12
DENSE_OBSERVATION_CACHE_MAX_ITEMS = 2
ANALYSIS_MEDIA_CACHE_MAX_ITEMS = 2
ANALYSIS_MEDIA_TTL_SECONDS = 20 * 60
P_EYE_V3_RUNNER = ROOT / "scripts" / "run_p_eye_product_v3.py"
P_EYE_PRODUCT_CACHE_VERSION = "pose-identity-v33-launch-contact-search"
P_EYE_PRODUCT_RUNNER_REVISION = "pose-multitrack-event-retry-v30-launch-contact-search"
# Full-resolution CPU runs of the four-eye stack take several times longer.
# Keep the CUDA guard, but do not kill supported CPU fallback runs at 5 minutes.
P_EYE_V3_TIMEOUT_SECONDS = 900 if torch is None or not torch.cuda.is_available() else 300


def get_custom_model() -> YOLO:
    global custom_model
    if custom_model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=500, detail="主篮球检测模型文件缺失，请检查安装")
        custom_model = YOLO(str(MODEL_PATH))
    return custom_model


def get_coco_model() -> YOLO:
    global coco_model
    if coco_model is None:
        if not COCO_MODEL_PATH.exists():
            raise HTTPException(status_code=500, detail="通用目标检测模型文件缺失，请检查安装")
        coco_model = YOLO(str(COCO_MODEL_PATH))
    return coco_model


def get_pose_model() -> YOLO:
    global pose_model
    if pose_model is None:
        if not POSE_MODEL_PATH.exists():
            raise HTTPException(status_code=500, detail="人体骨架模型文件缺失，请检查安装")
        pose_model = YOLO(str(POSE_MODEL_PATH))
    return pose_model


def get_running_display_pose_model() -> Any:
    global running_display_pose_model
    if running_display_pose_model is None:
        from rtmlib import Body

        running_display_pose_model = Body(
            to_openpose=False,
            mode="balanced",
            backend="onnxruntime",
            device="cpu",
        )
    return running_display_pose_model


def env_truthy(name: str) -> bool:
    value = os.getenv(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def release_ball_detector_enabled() -> bool:
    # The specialist weight is intentionally not part of the minimal public
    # bundle. Research/product hosts opt in explicitly when that weight exists.
    value = os.getenv("ENABLE_RELEASE_BALL_DETECTOR", "0")
    return value.strip().lower() not in {"0", "false", "no", "off"}


def p_eye_v3_enabled() -> bool:
    # The V3 runner executes the frozen research benchmark (including both
    # RF-DETR variants) on CPU. It is deliberately opt-in for interactive use.
    return env_truthy("ENABLE_P_EYE_V3")


def p_eye_v3_product_usable(result: dict[str, Any] | None) -> bool:
    if not result or result.get("qualification", {}).get("status") != "AVAILABLE":
        return False
    if result.get("status") in {"V3_APPLIED", "V3_DUAL_WRIST_RELEASE_FALLBACK"}:
        return True
    if result.get("status") == "V3_MATCHING_EPOCH_PRESERVED_STRONGER_AVAILABLE_A2":
        strict = result.get("strict_release_frame")
        epoch = result.get("release_epoch_frames") or []
        trusted = result.get("trusted_flight_frames") or []
        track = {item.get("frame_index"): item for item in result.get("track") or []}
        return (
            result["qualification"].get("reason") == "direct_ball_and_shot_action_evidence_sufficient"
            and isinstance(strict, int)
            and len(epoch) == 2 and all(isinstance(frame, int) for frame in epoch)
            and 0 <= epoch[0] < epoch[1] == strict
            and len(trusted) == 2 and all(isinstance(frame, int) for frame in trusted)
            and trusted[0] == strict + 1 and trusted[1] >= trusted[0]
            and any(
                item.get("status") == result["status"]
                for item in result.get("selection_detail") or []
            )
            and all(
                str(track.get(frame, {}).get("observation_type") or "").startswith("OBSERVED")
                for frame in range(trusted[0], trusted[1] + 1)
            )
        )
    if result.get("status") == "V3_POSE_EVENT_ACTION_RETRY":
        strict = result.get("strict_release_frame")
        epoch = result.get("release_epoch_frames") or []
        trusted = result.get("trusted_flight_frames") or []
        retry = result.get("release_fallback") or {}
        retry_detail = next((
            item for item in result.get("selection_detail") or []
            if item.get("status") == "POSE_EVENT_ACTION_RETRY"
        ), {})
        if not (
            isinstance(strict, int)
            and len(epoch) == 2 and all(isinstance(frame, int) for frame in epoch)
            and 0 <= epoch[0] < epoch[1] == strict
            and len(trusted) == 2 and all(isinstance(frame, int) for frame in trusted)
            and trusted[0] == strict + 1 and trusted[1] >= trusted[0]
            and retry.get("status") == "POSE_EVENT_ACTION_RETRY"
            and retry.get("release_frame") == strict
            and isinstance(retry.get("selected_pose_frame"), int)
            and retry.get("selected_side") in {"left", "right"}
            and retry_detail == retry
        ):
            return False
        reason = result["qualification"].get("reason")
        if reason == "direct_ball_and_shot_action_evidence_sufficient":
            return True
        track = {item.get("frame_index"): item for item in result.get("track") or []}
        return (
            reason == "pose_event_direct_top_exit_candidate"
            and int(result["qualification"].get("direct_count") or 0) >= 3
            and all(
                track.get(frame, {}).get("observation_type") == "OBSERVED_MULTI_EYE"
                and track[frame].get("is_strong_anchor")
                for frame in range(trusted[0], trusted[1] + 1)
            )
        )
    if result.get("status") != "V3_OPPOSITE_ARM_ACTION_RETRY":
        return False
    qualification = result.get("qualification") or {}
    strict = result.get("strict_release_frame")
    epoch = result.get("release_epoch_frames") or []
    trusted = result.get("trusted_flight_frames") or []
    retry = result.get("release_fallback") or {}
    retry_detail = next((
        item for item in result.get("selection_detail") or []
        if item.get("status") == "OPPOSITE_ARM_ACTION_RETRY"
    ), {})
    if not (
        isinstance(strict, int)
        and len(epoch) == 2 and all(isinstance(frame, int) for frame in epoch)
        and 0 < epoch[1] - epoch[0] <= 3 and epoch[1] == strict
        and len(trusted) == 2 and all(isinstance(frame, int) for frame in trusted)
        and trusted[0] == strict + 1 and trusted[1] >= trusted[0]
        and retry.get("status") == "OPPOSITE_ARM_ACTION_RETRY"
        and retry.get("release_frame") == strict
        and isinstance(retry.get("rejected_release_frame"), int)
        and retry.get("rejected_release_frame") < strict
        and retry.get("selected_side") in {"left", "right"}
        and retry_detail.get("release_frame") == strict
        and retry_detail.get("rejected_release_frame") == retry.get("rejected_release_frame")
        and retry_detail.get("selected_side") == retry.get("selected_side")
    ):
        return False
    trusted_status = (
        result.get("trusted_flight_status")
        or qualification.get("trusted_flight_status")
        or retry.get("trusted_flight_status")
    )
    if trusted_status in {"AVAILABLE", "AVAILABLE_SHORT_TOP_EXIT"}:
        return True
    # v21 omits this status; accept only its complete serialized short-top-exit proof.
    track = {item.get("frame_index"): item for item in result.get("track") or []}
    return (
        trusted_status is None
        and qualification.get("reason") == "opposite_arm_direct_top_exit_candidate"
        and int(qualification.get("direct_count") or 0) >= 3
        and trusted[1] - trusted[0] <= 2
        and all(
            track.get(frame, {}).get("observation_type") == "OBSERVED_MULTI_EYE"
            and track[frame].get("is_strong_anchor")
            for frame in trusted
        )
    )


def publish_p_eye_contract(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Expose execution separately from evidence qualification."""
    if result is None:
        return None
    published = {**result}
    execution_status = result.get("execution_status") or result.get("status") or "UNKNOWN"
    qualification = result.get("qualification")
    evidence_status = (
        qualification.get("status") if isinstance(qualification, dict) else qualification
    ) or "WITHHELD"
    published.update(
        execution_status=execution_status,
        evidence_status=evidence_status,
        publishable=p_eye_v3_product_usable(result),
        status_semantics="execution_result_legacy",
    )
    return published


def enrich_weak_p_eye_pose_track(video_path: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Fill unusable single-shooter research poses with the product pose model."""
    release = result.get("strict_release_frame")
    rows = copy.deepcopy(result.get("pose_track") or [])
    if not isinstance(release, int) or not rows:
        return result

    def visible(pose: dict[str, Any] | None) -> int:
        if not pose:
            return 0
        if isinstance(pose.get("metrics"), dict):
            return int(pose["metrics"].get("visible_keypoints") or 0)
        keypoints = pose.get("keypoints") or []
        if keypoints and isinstance(keypoints[0], dict):
            return sum(float(item.get("confidence") or 0) >= 0.25 for item in keypoints)
        scores = pose.get("temporal_reliability") or pose.get("confidence") or []
        return sum(float(score or 0) >= 0.25 for score in scores)

    targets = [
        row for row in rows
        if release - 30 <= int(row.get("frame_index", -10_000)) <= release + 15
        and visible(row.get("pose")) < 7
    ]
    if not targets:
        return result
    frames = [read_frame(video_path, int(row["frame_index"])) for row in targets]
    replacements = 0
    poses = detect_shooter_poses(frames)
    for row, pose in zip(targets, poses):
        if (
            pose
            and int(pose.get("competing_person_count") or 0) == 1
            and not pose.get("identity_break")
            and not pose.get("identity_ambiguous")
            and visible(pose) >= 12
        ):
            row["pose"] = pose
            replacements += 1
    if not replacements:
        return result
    return {
        **result,
        "pose_track": rows,
        "product_pose_fallback": {
            "status": "APPLIED_SINGLE_SHOOTER_ONLY",
            "replaced_frame_count": replacements,
        },
    }


def release_cached_inference_models() -> None:
    """Free completed local inference models before the isolated P-EYE run."""
    global custom_model, coco_model, pose_model, running_display_pose_model
    global release_ball_model, release_ball_model_path

    custom_model = coco_model = pose_model = running_display_pose_model = release_ball_model = None
    release_ball_model_path = None
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def p_eye_anchor_release_mismatch(
    result: dict[str, Any], pose_release_frame: int | None = None,
    strict_local_release_frame: int | None = None,
) -> bool:
    anchor = (result.get("anchor") or {}).get("frame")
    release = result.get("strict_release_frame")
    if not isinstance(anchor, int) or not isinstance(release, int) or abs(release - anchor) <= 8:
        return False
    if (result.get("anchor") or {}).get("source") == "late_strong_reverse_correspondence":
        qualification = result.get("qualification") or {}
        fallback = result.get("release_fallback") or {}
        epoch = result.get("release_epoch_frames") or []
        proof = next((
            item for item in result.get("selection_detail") or []
            if item.get("status") == "LATE_STRONG_BALL_REVERSE_CORRESPONDENCE"
        ), {})
        track = {
            item["frame_index"]: item for item in result.get("track") or []
            if isinstance(item.get("frame_index"), int)
        }
        return not (
            release < anchor
            and fallback.get("status") == "LATE_STRONG_BALL_REVERSE_CORRESPONDENCE"
            and fallback.get("release_frame") == release
            and fallback.get("anchor_frame") == anchor
            and epoch == [release - 1, release]
            and proof.get("contact_frame") == release - 1
            and proof.get("release_frame") == release
            and int(qualification.get("direct_flight_count") or 0) >= 12
            and float(qualification.get("direct_multi_eye_fraction") or 0) >= 0.80
            and float(qualification.get("flight_span_diameters") or 0) >= 10.0
            and track.get(anchor, {}).get("is_strong_anchor")
            and track.get(release - 1, {}).get("observation_type") == "OBSERVED_MULTI_EYE"
        )
    # A ball can stay in the shooting hand for >8 frames; accept that longer
    # interval only when both eyes, the pose release, and the whole track agree.
    epoch = result.get("release_epoch_frames") or []
    track = {
        item["frame_index"]: item for item in result.get("track") or []
        if isinstance(item.get("frame_index"), int)
    }
    poses = {
        item["frame_index"]: item.get("pose") or {}
        for item in result.get("pose_track") or []
        if isinstance(item.get("frame_index"), int)
    }
    narrow_eye_epoch = (
        isinstance(pose_release_frame, int)
        and abs(pose_release_frame - release) <= 3
        and len(epoch) == 2 and all(isinstance(frame, int) for frame in epoch)
        and epoch[1] == release and 0 < epoch[1] - epoch[0] <= 2
    )
    independent_strict_match = strict_local_release_frame == release
    if (release <= anchor or release - anchor > 45
            or not (narrow_eye_epoch or independent_strict_match)
            or not track.get(anchor, {}).get("is_strong_anchor")
            or not track.get(release, {}).get("is_strong_anchor")
            or track[release].get("observation_type") != "OBSERVED_MULTI_EYE"):
        return True
    selected = [track.get(frame, {}) for frame in range(anchor, release + 1)]
    observed = [item for item in selected if str(item.get("observation_type") or "").startswith("OBSERVED")]
    selected_poses = [poses.get(frame, {}) for frame in range(anchor, release + 1)]
    shooter_ids = {pose.get("shooter_track_id") for pose in selected_poses}
    if (len(observed) < .9 * len(selected) or len(shooter_ids) != 1
            or None in shooter_ids or any(pose.get("identity_break") for pose in selected_poses)):
        return True
    for first, second in zip(observed, observed[1:]):
        gap = second["frame_index"] - first["frame_index"]
        size = min(first.get("apparent_short_side_px") or 0,
                   second.get("apparent_short_side_px") or 0)
        if (gap > 2 or size <= 0 or math.hypot(
                second["center_x_px"] - first["center_x_px"],
                second["center_y_px"] - first["center_y_px"],
        ) > 2 * size * gap):
            return True
    return False


def p_eye_pre_release_identity_discontinuity(result: dict[str, Any]) -> bool:
    release = result.get("strict_release_frame")
    if not isinstance(release, int):
        return False
    observed = [
        item for item in result.get("track") or []
        if release - 8 <= item.get("frame_index", -1) <= release
        and item.get("observation_type") == "OBSERVED_MULTI_EYE"
    ]
    jumps = 0
    for first, second in zip(observed, observed[1:]):
        gap = second["frame_index"] - first["frame_index"]
        size = min(first.get("apparent_short_side_px") or 0,
                   second.get("apparent_short_side_px") or 0)
        if not 0 < gap <= 2 or size <= 0:
            continue
        distance = math.hypot(
            second["center_x_px"] - first["center_x_px"],
            second["center_y_px"] - first["center_y_px"],
        )
        if distance > 5 * size * gap:
            jumps += 1
    return jumps >= 2


def p_eye_shooter_pose_mismatch(
    result: dict[str, Any], selected_pose: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Reject a research track attached to a different visible player."""
    release = result.get("strict_release_frame")
    if release is None or not selected_pose:
        return None
    eye = next((item.get("pose") for item in result.get("pose_track") or []
                if item.get("frame_index") == release), None)
    if not eye or int(eye.get("person_count") or 0) < 2:
        return None
    product_points = selected_pose.get("keypoints") or []
    eye_points = eye.get("keypoints") or []
    eye_confidence = eye.get("confidence") or []
    if len(product_points) < 17 or len(eye_points) < 17 or len(eye_confidence) < 17:
        return None
    indices = (5, 6, 11, 12, 15, 16)
    if any(product_points[i].get("confidence", 0) < 0.4 or eye_confidence[i] < 0.4
           for i in indices):
        return None
    product_pelvis = [(product_points[11][axis] + product_points[12][axis]) / 2
                      for axis in ("x", "y")]
    eye_pelvis = [(eye_points[11][axis] + eye_points[12][axis]) / 2
                  for axis in (0, 1)]
    shoulder_y = (product_points[5]["y"] + product_points[6]["y"]) / 2
    ankle_y = (product_points[15]["y"] + product_points[16]["y"]) / 2
    body_height = abs(ankle_y - shoulder_y) * 1.25
    if body_height < 30:
        return None
    gap = math.dist(product_pelvis, eye_pelvis) / body_height
    return {
        "status": "MISMATCH" if gap >= 0.55 else "MATCH",
        "basis": "product_primary_pose_vs_research_release_pose",
        "release_frame": int(release),
        "pelvis_gap_body_heights": round(gap, 3),
    }


def p_eye_failure_message(exc: Exception) -> str:
    runner_tail = getattr(exc, "output", None)
    return f"{type(exc).__name__}: {exc}" + (
        f"\n{str(runner_tail)[-1200:]}" if runner_tail else ""
    )


def run_p_eye_v3(
    video_path: Path, source_sha256: str | None = None,
    pose_release_hint: int | None = None, product_release_pose: dict[str, Any] | None = None,
    product_pose_frames: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    work_root = Path(os.getenv("P_EYE_PRODUCT_TEMP_DIR", tempfile.gettempdir()))
    work_root.mkdir(parents=True, exist_ok=True)
    if source_sha256 is None:
        digest = hashlib.sha256()
        with video_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        source_sha256 = digest.hexdigest()
    cache_root = Path(
        os.getenv("P_EYE_PRODUCT_CACHE_DIR", ROOT / "artifacts" / "p_eye_product_cache")
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{source_sha256}-{P_EYE_PRODUCT_CACHE_VERSION}.json"
    request_context_sha256 = hashlib.sha256(json.dumps(
        {"pose_release_hint": pose_release_hint, "product_release_pose": product_release_pose,
         "product_pose_frames": product_pose_frames},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    if cache_path.is_file():
        try:
            result = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            result = None
        anchor = (result or {}).get("anchor") if isinstance(result, dict) else None
        stale_temporal_anchor = bool(
            isinstance(anchor, dict)
            and anchor.get("source") == "pose_sidecar_temporal_launch"
            and not str(anchor.get("candidate_id") or "").startswith(f"f{anchor.get('frame')}:")
        )
        if (
            isinstance(result, dict)
            and result.get("request_context_sha256") == request_context_sha256
            and result.get("runner_revision") == P_EYE_PRODUCT_RUNNER_REVISION
            and not stale_temporal_anchor
        ):
            result["cache_status"] = "HIT"
            return result
    output = Path(tempfile.mkdtemp(prefix="p-eye-product-v3-", dir=work_root))
    try:
        product_pose_path = output / "product_release_pose.json"
        if product_release_pose:
            product_pose_path.write_text(
                json.dumps(product_release_pose, ensure_ascii=False), encoding="utf-8"
            )
        product_context_path = output / 'product_pose_context.json'
        if product_pose_frames:
            product_context_path.write_text(json.dumps({
                'source_video_sha256': source_sha256, 'frames': product_pose_frames,
            }), encoding='utf-8')
        configured_python = os.getenv("P_EYE_PYTHON") or sys.executable
        command = [configured_python] + [
            str(P_EYE_V3_RUNNER), "--video", str(video_path), "--output-dir", str(output),
            "--source-sha256", source_sha256,
            *(["--pose-release-hint", str(pose_release_hint)] if pose_release_hint is not None else []),
            *(["--product-release-pose", str(product_pose_path)] if product_release_pose else []),
            *(["--product-pose-context", str(product_context_path)] if product_pose_frames else []),
        ]
        log_path = output / "runner.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
            try:
                returncode = process.wait(
                    timeout=float(os.getenv("P_EYE_V3_TIMEOUT_SECONDS", P_EYE_V3_TIMEOUT_SECONDS))
                )
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                    )
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
        runtime_stdout_tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        if returncode:
            raise subprocess.CalledProcessError(returncode, command, output=runtime_stdout_tail)
        result = json.loads((output / "P_EYE_PRODUCT_V3_RESULT.json").read_text(encoding="utf-8"))
        if result.get("runner_revision") != P_EYE_PRODUCT_RUNNER_REVISION:
            raise RuntimeError(
                f"P-EYE runner revision mismatch: expected {P_EYE_PRODUCT_RUNNER_REVISION}, "
                f"got {result.get('runner_revision') or 'missing'}"
            )
        result["runtime_stdout_tail"] = runtime_stdout_tail
        result["request_context_sha256"] = request_context_sha256
        pending_cache_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=cache_root, delete=False,
                prefix=f"{cache_path.name}.", suffix=".tmp",
            ) as cache_file:
                pending_cache_path = Path(cache_file.name)
                json.dump(result, cache_file, ensure_ascii=False)
            pending_cache_path.replace(cache_path)
        finally:
            if pending_cache_path is not None:
                pending_cache_path.unlink(missing_ok=True)
        result["cache_status"] = "MISS_STORED"
        return result
    finally:
        shutil.rmtree(output, ignore_errors=True)


def p_eye_v3_to_ball_track(result: dict[str, Any], meta: dict[str, Any]) -> BallTrackEvidence:
    fps = float(meta.get("fps") or 0)
    frames = []
    for item in result.get("track") or []:
        frame_index = int(item["frame_index"])
        direct = str(item.get("observation_type") or "").startswith("OBSERVED")
        bbox = p_eye_bbox(item) if direct else None
        detection = (
            BallTrackDetection(
                bbox=bbox,
                center_x_px=float(item["center_x_px"]),
                center_y_px=float(item["center_y_px"]),
                confidence=float(item.get("local_fusion_score") or item.get("raw_confidence") or 0),
                source="p_eye_recovery_v3",
            )
            if direct and bbox
            else None
        )
        frames.append(
            BallTrackFrameEvidence(
                frame_index=frame_index,
                time_s=frame_index / fps if fps else None,
                detections=[detection] if detection else [],
                bbox=detection.bbox if detection else None,
                center_x_px=detection.center_x_px if detection else None,
                center_y_px=detection.center_y_px if detection else None,
                confidence=detection.confidence if detection else None,
                source=detection.source if detection else None,
                timestamp_source="fps_fallback",
                status="ok" if detection else "ambiguous_tracker_gap",
            )
        )
    detected = sum(bool(item.detections) for item in frames)
    return BallTrackEvidence(
        status=("ok" if result.get("qualification", {}).get("status") == "AVAILABLE" else "withheld"),
        start_frame=frames[0].frame_index if frames else None,
        end_frame=frames[-1].frame_index if frames else None,
        fps=fps or None,
        image_width_px=int(meta.get("width") or 0) or None,
        image_height_px=int(meta.get("height") or 0) or None,
        requested_frame_count=len(frames),
        observed_frame_count=len(frames),
        detection_frame_count=detected,
        missing_frame_count=len(frames) - detected,
        frames=frames,
        actual_timestamps=[item.time_s for item in frames if item.time_s is not None],
        reason=result.get("qualification", {}).get("reason"),
        warnings=["development_candidate_not_independently_qualified"],
    )


def product_pose(pose: dict[str, Any] | None) -> dict[str, Any] | None:
    if not pose:
        return None
    xy = pose.get("keypoints") or []
    confidence = pose.get("temporal_reliability") or pose.get("confidence") or []
    if len(xy) != len(KEYPOINT_NAMES) or len(confidence) != len(KEYPOINT_NAMES):
        return None
    keypoints = [
        {
            "name": KEYPOINT_NAMES[index],
            "x": float(point_xy[0]),
            "y": float(point_xy[1]),
            "confidence": float(confidence[index]),
        }
        for index, point_xy in enumerate(xy)
    ]
    return {
        "keypoints": keypoints,
        "metrics": pose_metrics(keypoints),
        "model": pose.get("pose_model") or "RTMPose-m Body7 256x192",
        "correction_status": pose.get("correction_status"),
        "pose_observation_type": pose.get("pose_observation_type") or "OBSERVED_MODEL_POSE",
        "raw_derived_status": pose.get("raw_derived_status"),
        "crop_status": pose.get("crop_status"),
    }


def action_product_pose(pose: dict[str, Any] | None) -> dict[str, Any] | None:
    """Accept either the product YOLO pose or the research pose representation."""
    keypoints = pose.get("keypoints") if pose else None
    if (
        isinstance(keypoints, list)
        and len(keypoints) == len(KEYPOINT_NAMES)
        and keypoints
        and isinstance(keypoints[0], dict)
    ):
        return pose
    return product_pose(pose)


def p_eye_bbox(item: dict[str, Any] | None) -> list[float] | None:
    if not item:
        return None
    bbox = item.get("bbox_xyxy")
    if bbox and len(bbox) == 4:
        return [float(value) for value in bbox]
    size = float(item.get("apparent_short_side_px") or 0)
    center_x = item.get("center_x_px")
    center_y = item.get("center_y_px")
    if size <= 0 or center_x is None or center_y is None:
        return None
    half = size / 2
    return [
        float(center_x) - half,
        float(center_y) - half,
        float(center_x) + half,
        float(center_y) + half,
    ]


def apply_p_eye_v3_to_dense(
    evidence: DenseBallObservationEvidence,
    result: dict[str, Any],
) -> DenseBallObservationEvidence:
    selected = {int(item["frame_index"]): item for item in result.get("track") or []}
    supported = {
        int(item["frame_index"]): item
        for item in result.get("supported_display_track") or []
    }
    poses = {
        int(item["frame_index"]): product_pose(item.get("pose"))
        for item in result.get("pose_track") or []
    }
    frames = []
    for frame in evidence.frames:
        item = selected.get(frame.frame_index)
        direct = item and str(item.get("observation_type") or "").startswith("OBSERVED")
        bbox = p_eye_bbox(item) if direct else None
        observation = (
            BallObservationCandidate(
                bbox=bbox,
                center_x_px=float(item["center_x_px"]),
                center_y_px=float(item["center_y_px"]),
                confidence=float(item.get("local_fusion_score") or item.get("raw_confidence") or 0),
                source="p_eye_recovery_v3",
            )
            if bbox
            else None
        )
        display_item = supported.get(frame.frame_index) if observation is None else None
        display_bbox = p_eye_bbox(display_item)
        display_estimate = (
            {
                "bbox": display_bbox,
                "center_x_px": float(display_item["center_x_px"]),
                "center_y_px": float(display_item["center_y_px"]),
                "source": "model_supported_continuation",
                "evidence_tier": "SUPPORTED_LOW_EVIDENCE",
            }
            if display_item and display_bbox
            else frame.display_ball_estimate
        )
        frames.append(
            replace(
                frame,
                selected_ball_observation=observation,
                confidence=observation.confidence if observation else None,
                bbox=observation.bbox if observation else None,
                center_x_px=observation.center_x_px if observation else None,
                center_y_px=observation.center_y_px if observation else None,
                track_membership=item is not None,
                pose=poses.get(frame.frame_index),
                display_ball_estimate=display_estimate,
            )
        )
    selected_count = sum(item.selected_ball_observation is not None for item in frames)
    return replace(
        evidence,
        frames=frames,
        unique_selected_observation_count=selected_count,
        missing_frame_count=max(evidence.scanned_frame_count - selected_count, 0),
    )


def configured_release_ball_model_path() -> Path | None:
    configured = os.getenv("RELEASE_BALL_MODEL_PATH")
    if configured is None:
        return DEFAULT_RELEASE_BALL_MODEL_PATH
    raw = configured.strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def get_release_ball_model() -> tuple[YOLO | None, Path | None, str | None]:
    global release_ball_model
    global release_ball_model_path

    model_path = configured_release_ball_model_path()
    if not release_ball_detector_enabled():
        return None, model_path, "disabled_by_configuration"
    if model_path is None:
        return None, None, "disabled_by_missing_model"
    if not model_path.exists():
        return None, model_path, "model_missing"

    if release_ball_model is None or release_ball_model_path != model_path:
        release_ball_model = YOLO(str(model_path))
        release_ball_model_path = model_path
    return release_ball_model, model_path, None


def base_release_ball_evidence(status: str, release_frame_index: int | None = None) -> dict[str, Any]:
    model_path = configured_release_ball_model_path()
    return {
        "enabled": True,
        "status": status,
        "detector_type": "release_ball_yolo",
        "model_path": str(model_path) if model_path else None,
        "window_radius": RELEASE_BALL_WINDOW_RADIUS,
        "release_frame_index": release_frame_index,
        "frames": [],
        "best_frame": None,
    }


def encode_jpeg(frame, quality: int = 86) -> str:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="生成证据画面失败")
    encoded = base64.b64encode(buffer).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def publish_analysis_frame_images(
    payload: dict[str, Any], source_sha256: str,
) -> dict[str, Any]:
    """Move dense review JPEGs out of JSON and expose short-lived local URLs."""
    now = time.time()
    media: dict[int, bytes] = {}
    for frame in payload.get("frames") or []:
        value = frame.get("image_data_url")
        if not isinstance(value, str) or not value.startswith("data:image/jpeg;base64,"):
            continue
        try:
            jpeg = base64.b64decode(value.split(",", 1)[1], validate=True)
        except (ValueError, TypeError):
            continue
        frame_index = int(frame["frame_index"])
        media[frame_index] = jpeg
        frame["image_data_url"] = (
            f"/api/analysis-media/{source_sha256}/frame/{frame_index}.jpg"
        )

    with analysis_media_lock:
        expired = [
            key for key, item in analysis_media_cache.items()
            if now - float(item["created_at"]) > ANALYSIS_MEDIA_TTL_SECONDS
        ]
        for key in expired:
            analysis_media_cache.pop(key, None)
        analysis_media_cache[source_sha256] = {"created_at": now, "frames": media}
        analysis_media_cache.move_to_end(source_sha256)
        while len(analysis_media_cache) > ANALYSIS_MEDIA_CACHE_MAX_ITEMS:
            analysis_media_cache.popitem(last=False)

    payload["frame_media"] = {
        "delivery": "short_lived_local_urls",
        "frame_count": len(media),
        "retention_seconds": ANALYSIS_MEDIA_TTL_SECONDS,
    }
    return payload


def video_metadata(video_path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise HTTPException(status_code=400, detail="无法读取这个视频，请尝试 MP4 或 MOV 格式")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        reported_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width_value = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height_value = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not all(math.isfinite(value) and value > 0 for value in (fps, width_value, height_value)):
            raise HTTPException(status_code=400, detail="视频信息无效，无法读取帧率或画面尺寸")
        width, height = int(width_value), int(height_value)

        frame_count = int(reported_count) if math.isfinite(reported_count) and reported_count > 0 else 0
        seeked = capture.set(cv2.CAP_PROP_POS_FRAMES, max(frame_count - 1, 0))
        readable = seeked and capture.read()[0]
        if not readable:
            # Some containers report frames beyond the decodable end of the video.
            capture.release()
            capture = cv2.VideoCapture(str(video_path))
            frame_count = 0
            while capture.grab():
                frame_count += 1
        if frame_count <= 0:
            raise HTTPException(status_code=400, detail="视频中没有可读取的画面")
    finally:
        capture.release()
    duration = frame_count / fps
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }


def assess_video_timing_quality(video_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Withhold physical timing when decoded content contains an edited hold."""
    fps = float(meta.get("fps") or 0)
    window = max(12, min(36, round(fps * 0.6)))
    required = math.ceil(window * 0.8)
    threshold = 0.08
    capture = cv2.VideoCapture(str(video_path))
    previous = None
    near_static: list[bool] = []
    checked = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 64))
            if previous is not None:
                near_static.append(float(cv2.absdiff(gray, previous).mean()) <= threshold)
            previous = gray
            checked += 1
    finally:
        capture.release()

    # shortcut: this catches long held/repeated sections, not smooth speed ramps without edit metadata.
    for start in range(max(0, len(near_static) - window + 1)):
        if sum(near_static[start:start + window]) >= required:
            return {
                "status": "WITHHELD",
                "reason": "long_near_static_frame_window",
                "supports_physical_timing": False,
                "evidence": {
                    "start_frame": start,
                    "end_frame": start + window,
                    "near_static_transition_count": sum(near_static[start:start + window]),
                    "transition_count": window,
                },
                "checked_frame_count": checked,
            }
    return {
        "status": "AVAILABLE",
        "reason": None,
        "supports_physical_timing": True,
        "checked_frame_count": checked,
    }


def apply_timing_quality(action: dict[str, Any], timing_quality: dict[str, Any]) -> dict[str, Any]:
    action["timing_quality"] = timing_quality
    if timing_quality.get("supports_physical_timing"):
        return action

    def scrub(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if (
                    key == "time_s"
                    or key.endswith(("_ms", "_mps", "_deg_s"))
                    or "_ms_" in key
                ):
                    value[key] = None
                else:
                    scrub(child)
        elif isinstance(value, list):
            for child in value:
                scrub(child)

    scrub(action)
    if action.get("pre_release_motion_pause"):
        action["pre_release_motion_pause"] = {
            "status": "WITHHELD",
            "reason": "untrusted_video_cadence",
        }
    if isinstance(action.get("coordination_v2"), dict):
        action["coordination_v2"].update(
            status="WITHHELD_TIMEBASE",
            reason="视频包含长时间定格或重复画面，动作时序暂不输出。",
        )
    return action


def p_eye_release_epoch(result: dict[str, Any] | None) -> tuple[int, int] | None:
    if not result:
        return None
    epoch = result.get("release_epoch_frames") or []
    strict = result.get("strict_release_frame")
    if (
        len(epoch) == 2
        and all(isinstance(frame, int) for frame in epoch)
        and epoch[0] <= epoch[1]
        and epoch[1] == strict
    ):
        return int(epoch[0]), int(epoch[1])
    return None


def apply_p_eye_release_semantics(
    action: dict[str, Any], result: dict[str, Any], fps: float,
) -> dict[str, Any]:
    if action.get("status") != "AVAILABLE" or not isinstance(
        result.get("strict_release_frame"), int
    ):
        return action
    epoch = p_eye_release_epoch(result)
    if epoch is None:
        action["release_event_status"] = "CONFIRMED_STRICT_P_EYE"
        return action

    lower, upper = epoch
    uncertainty_frames = upper - lower
    uncertainty_ms = round(uncertainty_frames * 1000 / fps) if fps else None
    action.update(
        release_epoch_frames=[lower, upper],
        release_uncertainty_frames=uncertainty_frames,
        release_uncertainty_ms=uncertainty_ms,
        release_reference_frame=upper,
        release_reference_role=(
            "strict_release_frame" if lower == upper else "first_free_upper_bound"
        ),
        release_event_status=(
            "CONFIRMED_STRICT_P_EYE"
            if lower == upper else "CONFIRMED_P_EYE_INTERVAL"
        ),
    )
    if lower == upper:
        return action

    def attach_relative_range(item: dict[str, Any] | None) -> None:
        frame = item.get("frame_index") if isinstance(item, dict) else None
        if isinstance(frame, int) and fps:
            item["relative_to_release_ms_range"] = [
                round((frame - upper) * 1000 / fps),
                round((frame - lower) * 1000 / fps),
            ]
            item["relative_to_release_ms"] = None

    for key in (
        "deepest_knee_bend",
        "peak_knee_extension",
        "peak_hip_extension",
        "peak_elbow_extension",
        "pelvis_apex",
    ):
        attach_relative_range(action.get(key))

    def mark_phases(phases: list[dict[str, Any]]) -> None:
        for phase in phases:
            if phase.get("key") == "release":
                phase.update(start_frame=lower, end_frame=upper)
            elif phase.get("key") == "upward_drive":
                phase["end_frame"] = min(int(phase["end_frame"]), lower - 1)
        phases[:] = [
            phase for phase in phases
            if int(phase["start_frame"]) <= int(phase["end_frame"])
        ]

    mark_phases(action.get("phases") or [])
    coordination = action.get("coordination_v2") or {}
    mark_phases(coordination.get("phases") or [])
    timeline = coordination.get("timeline") or []
    for item in timeline:
        if item.get("key") == "release":
            item.update(
                status="MODEL_CONFIRMED_INTERVAL",
                frame_range=[lower, upper],
                frame_role="first_free_upper_bound",
                relative_to_release_ms=None,
                relative_to_release_ms_range=[0, 0],
            )
        else:
            attach_relative_range(item)
    ball_rise = next(
        (item.get("frame_index") for item in timeline if item.get("key") == "ball_rise_start"),
        None,
    )
    coordination_metrics = coordination.setdefault("metrics", {})
    if isinstance(ball_rise, int) and fps:
        coordination_metrics["ball_rise_to_release_ms_range"] = [
            round((lower - ball_rise) * 1000 / fps),
            round((upper - ball_rise) * 1000 / fps),
        ]
        coordination_metrics["ball_rise_to_release_ms"] = None

    follow = action.get("follow_through_arm_evidence")
    if (
        isinstance(follow, dict)
        and isinstance(follow.get("window_ms"), list)
        and uncertainty_ms is not None
    ):
        follow["window_ms"] = [follow["window_ms"][0], follow["window_ms"][1] + uncertainty_ms]
        follow["window_reference"] = "release_epoch_possible_range"

    endpoint_keys = (
        "release_elbow_angle_deg",
        "release_torso_lean_deg",
        "hand_ball_distance_body_heights_at_release",
        "release_height_body_heights",
        "ball_lift_body_heights",
        "loading_to_release_pelvis_sway_body_heights",
        "loading_to_release_motion",
        "loading_to_release_torso_lean_change_deg",
    )
    action["release_sample"] = {
        "frame_index": upper,
        "role": "first_free_upper_bound",
        "exact_release": False,
        "measurements": {key: action.get(key) for key in endpoint_keys},
    }
    for key in endpoint_keys:
        action[key] = None
    return action


def build_p_eye_release_fusion(
    result: dict[str, Any], pose_release_frame: int | None,
) -> dict[str, Any]:
    strict_release = int(result["strict_release_frame"])
    epoch = p_eye_release_epoch(result)
    if epoch and epoch[0] < epoch[1]:
        return {
            "status": "ok",
            "final_source": "p_eye_recovery_v3_release_interval",
            "pose_release_frame_index": strict_release,
            "detector_release_frame_index": None,
            "detector_ball_frame_index": None,
            "evidence_scope": "release_event_interval",
            "release_epoch_frames": list(epoch),
            "final_release_frame_index": None,
            "frame_delta": None,
            "agreement_level": "interval_confirmed",
            "reason": "P-EYE confirmed a last-contact to first-free release interval.",
            "risk_flags": ["release_frame_is_interval_upper_bound"],
        }
    fusion = build_release_fusion_diagnostic(
        pose_release_frame,
        {"status": "ok", "best_frame": {"frame_index": strict_release}},
        strict_event=True,
    )
    fusion["final_source"] = "p_eye_recovery_v3_strict_release"
    fusion["final_release_frame_index"] = strict_release
    return fusion


def apply_timing_quality_to_measurement(
    measurement: dict[str, Any], timing_quality: dict[str, Any],
) -> dict[str, Any]:
    if timing_quality.get("supports_physical_timing"):
        return measurement
    result = copy.deepcopy(measurement)
    result["status"] = "UNRELIABLE"
    result["publishable"] = False
    result["release_time"] = None
    result["reason"] = "Video cadence contains a long held or repeated section."
    result["risk_flags"] = list(dict.fromkeys([
        *(result.get("risk_flags") or []), "untrusted_video_cadence",
    ]))

    def scrub_speed(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key.endswith("_mps"):
                    value[key] = None
                else:
                    scrub_speed(child)
        elif isinstance(value, list):
            for child in value:
                scrub_speed(child)

    scrub_speed(result)
    quality = result.setdefault("measurement_quality", {})
    quality.update(status="UNRELIABLE")
    quality["issues"] = list(dict.fromkeys([
        *(quality.get("issues") or []), "untrusted_video_cadence",
    ]))
    state = result.get("release_state")
    if isinstance(state, dict):
        state.update(
            status="UNRELIABLE",
            state_anchor_time=None,
            velocity_mps=None,
            speed_mps=None,
            release_time=None,
            qualification="UNQUALIFIED_TIMEBASE",
            reason="Video cadence is not qualified for physical time or speed.",
        )
        epoch = state.get("release_epoch")
        if isinstance(epoch, dict):
            for key in ("lower_time_s", "upper_time_s", "representative_time_s"):
                epoch[key] = None
        uncertainty = state.get("uncertainty")
        if isinstance(uncertainty, dict):
            uncertainty["speed_interval_mps"] = None
            uncertainty["release_epoch_interval_ms"] = None
    trusted = result.get("trusted_flight")
    if isinstance(trusted, dict):
        trusted["temporal_span_ms"] = None
    evidence = result.get("evidence")
    if isinstance(evidence, dict):
        evidence["actual_timestamps"] = []
        evidence["trusted_window_temporal_span_ms"] = None
        evidence["release_epoch_uncertainty_ms"] = None
        evidence["timestamp_source"] = "untrusted_video_cadence"
    return result


def publish_release_measurement(
    measurement: Any,
    timing_quality: dict[str, Any],
    p_eye_epoch: tuple[int, int] | None = None,
) -> dict[str, Any]:
    payload = measurement.to_dict()
    if p_eye_epoch and p_eye_epoch[0] < p_eye_epoch[1]:
        payload.update(
            release_event_status="AVAILABLE_INTERVAL",
            release_epoch_frames=list(p_eye_epoch),
            release_frame=None,
        )
    return apply_timing_quality_to_measurement(payload, timing_quality)


def read_frame(video_path: Path, frame_index: int):
    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise HTTPException(status_code=400, detail=f"无法读取视频第 {frame_index + 1} 帧，请换一段可正常播放的视频")
    return frame


def frame_timestamp(
    video_path: Path, frame_index: int, fps: float
) -> tuple[float | None, str]:
    """Read container PTS when available, otherwise make the fallback explicit."""
    fallback = frame_index / fps if fps > 0 else None
    capture = None
    try:
        capture = cv2.VideoCapture(str(video_path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, _ = capture.read()
        timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0)
        if ok and math.isfinite(timestamp_ms) and (timestamp_ms > 0 or frame_index == 0):
            return timestamp_ms / 1000, "pts"
    except Exception:
        pass
    finally:
        if capture is not None:
            capture.release()
    return fallback, "fps_fallback"


def angle(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    dot = bax * bcx + bay * bcy
    mag_a = math.hypot(bax, bay)
    mag_c = math.hypot(bcx, bcy)
    if mag_a == 0 or mag_c == 0:
        return 0.0
    value = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
    return math.degrees(math.acos(value))


def visible(kp: list[dict[str, float]], idx: int, threshold: float = 0.25) -> bool:
    return idx < len(kp) and kp[idx]["confidence"] >= threshold


def point(kp: list[dict[str, float]], idx: int) -> tuple[float, float]:
    return kp[idx]["x"], kp[idx]["y"]


def choose_shooting_side(kp: list[dict[str, float]]) -> str | None:
    candidates: list[tuple[str, float]] = []
    for side, wrist, elbow, shoulder in [
        ("left", 9, 7, 5),
        ("right", 10, 8, 6),
    ]:
        if visible(kp, wrist) and visible(kp, elbow) and visible(kp, shoulder):
            candidates.append((side, kp[wrist]["y"]))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[1])[0]


def pose_metrics(kp: list[dict[str, float]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "visible_keypoints": sum(1 for item in kp if item["confidence"] >= 0.25),
        "shooting_side": choose_shooting_side(kp),
    }

    side = metrics["shooting_side"]
    if side == "left" and all(visible(kp, idx) for idx in (5, 7, 9)):
        metrics["shooting_elbow_angle"] = round(angle(point(kp, 5), point(kp, 7), point(kp, 9)), 1)
    elif side == "right" and all(visible(kp, idx) for idx in (6, 8, 10)):
        metrics["shooting_elbow_angle"] = round(angle(point(kp, 6), point(kp, 8), point(kp, 10)), 1)

    knee_angles = []
    if all(visible(kp, idx) for idx in (11, 13, 15)):
        knee_angles.append(angle(point(kp, 11), point(kp, 13), point(kp, 15)))
    if all(visible(kp, idx) for idx in (12, 14, 16)):
        knee_angles.append(angle(point(kp, 12), point(kp, 14), point(kp, 16)))
    if knee_angles:
        metrics["min_knee_angle"] = round(min(knee_angles), 1)

    if all(visible(kp, idx) for idx in (5, 6, 11, 12)):
        shoulder_mid = ((kp[5]["x"] + kp[6]["x"]) / 2, (kp[5]["y"] + kp[6]["y"]) / 2)
        hip_mid = ((kp[11]["x"] + kp[12]["x"]) / 2, (kp[11]["y"] + kp[12]["y"]) / 2)
        dx = shoulder_mid[0] - hip_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]
        metrics["torso_lean_deg"] = round(abs(math.degrees(math.atan2(dx, max(dy, 1e-6)))), 1)

    return metrics


def midpoint(kp: list[dict[str, float]], a: int, b: int) -> tuple[float, float]:
    return (kp[a]["x"] + kp[b]["x"]) / 2, (kp[a]["y"] + kp[b]["y"]) / 2


def estimate_camera_view(frames: list[dict[str, Any]]) -> dict[str, Any]:
    ratios: list[float] = []
    used_frames = 0
    for frame in frames:
        pose = frame.get("pose")
        if not pose:
            continue
        kp = pose["keypoints"]
        if not all(visible(kp, idx) for idx in (5, 6, 11, 12)):
            continue

        shoulder_width = math.hypot(kp[5]["x"] - kp[6]["x"], kp[5]["y"] - kp[6]["y"])
        hip_width = math.hypot(kp[11]["x"] - kp[12]["x"], kp[11]["y"] - kp[12]["y"])
        shoulder_mid = midpoint(kp, 5, 6)
        hip_mid = midpoint(kp, 11, 12)
        torso_height = math.hypot(shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
        if torso_height <= 1:
            continue

        ratios.append(((shoulder_width + hip_width) / 2) / torso_height)
        used_frames += 1

    if not ratios:
        return {
            "view": "unknown",
            "view_label": "未知机位",
            "confidence": 0.0,
            "angle_reliability": "low",
            "angle_reliability_label": "偏低",
            "warning": "肩膀和髋部没有连续看清，暂时无法判断拍摄角度。",
        }

    avg_ratio = sum(ratios) / len(ratios)
    frame_factor = min(1.0, used_frames / 3)
    if avg_ratio < 0.42:
        view = "side"
        label = "侧面机位"
        confidence = min(0.95, (0.42 - avg_ratio) / 0.42 + 0.35) * frame_factor
        reliability = "medium"
        reliability_label = "中等"
        warning = "侧面拍摄适合观察手臂伸展、下沉和随挥，但页面上的角度仍是画面中的二维角度。"
    elif avg_ratio < 0.72:
        view = "diagonal"
        label = "斜侧面机位"
        confidence = (0.65 + min(0.25, abs(avg_ratio - 0.57))) * frame_factor
        reliability = "medium"
        reliability_label = "中等"
        warning = "斜侧面可以分析主要动作，但手肘和膝盖角度可能受到拍摄角度影响。"
    else:
        view = "front_or_back"
        label = "正面/后方机位"
        confidence = min(0.95, (avg_ratio - 0.72) / 0.72 + 0.35) * frame_factor
        reliability = "low"
        reliability_label = "偏低"
        warning = "从正面或背面拍摄时，手肘和膝盖角度可能不准确，只适合观察身体是否向左右移动。"

    return {
        "view": view,
        "view_label": label,
        "confidence": round(max(0.0, min(1.0, confidence)), 2),
        "angle_reliability": reliability,
        "angle_reliability_label": reliability_label,
        "torso_width_ratio": round(avg_ratio, 2),
        "used_frames": used_frames,
        "warning": warning,
    }


def detect_pose(frame) -> dict[str, Any] | None:
    results = get_pose_model().predict(frame, imgsz=640, conf=0.20, verbose=False, device=INFERENCE_DEVICE)
    return _pose_from_result(results[0]) if results else None


def detect_poses(frames: list[Any]) -> list[dict[str, Any] | None]:
    results = get_pose_model().predict(frames, imgsz=640, conf=0.20, verbose=False, device=INFERENCE_DEVICE)
    return [_pose_from_result(result) for result in results]


def detect_shooter_poses(
    frames: list[Any], selector: ShooterContinuitySelector | None = None,
) -> list[dict[str, Any] | None]:
    """Select one continuous person track instead of the largest person per frame."""
    results = get_pose_model().predict(frames, imgsz=640, conf=0.20, verbose=False, device=INFERENCE_DEVICE)
    selector = selector or ShooterContinuitySelector()
    poses = []
    for result in results:
        candidates = pose_candidates(result)
        selection = selector.select(candidates)
        candidate = selection.candidate
        if candidate is None:
            poses.append(None)
            continue
        keypoints = [
            {
                "name": KEYPOINT_NAMES[index],
                "x": float(point[0]),
                "y": float(point[1]),
                "confidence": float(candidate["confidence"][index]),
            }
            for index, point in enumerate(candidate["keypoints"])
        ]
        poses.append({
            "keypoints": keypoints,
            "metrics": pose_metrics(keypoints),
            "bbox_xyxy": [float(value) for value in candidate["bbox"]],
            "competing_person_count": int(candidate.get("person_count") or len(candidates)),
            "shooter_track_id": selection.track_id,
            "shooter_selection_confidence": selection.confidence,
            "identity_break": selection.identity_break,
            "identity_ambiguous": selection.ambiguous,
            "crop_status": selection.crop_status,
            "selection": "temporal_shooter_continuity",
        })
    return poses


def select_product_shooter_poses(
    candidates_by_frame: dict[int, list[dict[str, Any]]], frame_indices: list[int],
    release_frame: int,
) -> dict[int, dict[str, Any]]:
    """Anchor multi-person identity at the release pose, then track both directions."""
    if not frame_indices:
        return {}
    candidates = candidates_by_frame
    available = [index for index in frame_indices if candidates.get(index)]
    if not available:
        return {}
    anchor = min(available, key=lambda index: abs(index - release_frame))
    anchor_candidates = candidates.get(anchor, [])
    context = [candidates.get(index, []) for index in frame_indices if abs(index - anchor) <= 10]
    if len(context) >= 3:
        # A short-lived raised-arm hallucination must not seed the entire track.
        anchor_candidates = [
            candidate for candidate in anchor_candidates
            if sum(any(_continuity_score_between(candidate, other) >= 0.35
                       for other in options) for options in context) >= math.ceil(len(context) * 0.6)
        ]
    if not anchor_candidates:
        return {}
    release_candidate = release_pose_candidate(anchor_candidates)
    poses: dict[int, dict[str, Any]] = {}

    def attach(index: int, selection) -> None:
        candidate = selection.candidate
        if candidate is None:
            return
        keypoints = [
            {
                "name": KEYPOINT_NAMES[position],
                "x": float(point[0]),
                "y": float(point[1]),
                "confidence": float(candidate["confidence"][position]),
            }
            for position, point in enumerate(candidate["keypoints"])
        ]
        poses[index] = {
            "keypoints": keypoints,
            "metrics": pose_metrics(keypoints),
            "bbox_xyxy": [float(value) for value in candidate["bbox"]],
            "competing_person_count": int(candidate.get("person_count") or len(candidates.get(index, []))),
            "shooter_track_id": selection.track_id,
            "shooter_selection_confidence": selection.confidence,
            "identity_break": selection.identity_break,
            "identity_ambiguous": selection.ambiguous,
            "crop_status": selection.crop_status,
            "selection": "release_anchored_temporal_shooter_continuity",
        }

    if release_candidate is None:
        if len(anchor_candidates) > 1:
            return poses
        release_candidate = anchor_candidates[0] if anchor_candidates else None
    if release_candidate is None:
        selector = ShooterContinuitySelector()
        for index in frame_indices:
            attach(index, selector.select(candidates.get(index, [])))
        return poses

    for direction in (-1, 1):
        selector = ShooterContinuitySelector()
        attach(anchor, selector.select([release_candidate]))
        indices = (
            [index for index in reversed(frame_indices) if index < anchor]
            if direction < 0
            else [index for index in frame_indices if index > anchor]
        )
        for index in indices:
            attach(index, selector.select(candidates.get(index, [])))
    return poses


def sample_pose_sequence(video_path: Path, meta: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frame_count = int(meta["frame_count"])
    fps = float(meta["fps"])
    stride = max(1, round(fps / 20), math.ceil(frame_count / 300))
    capture = cv2.VideoCapture(str(video_path))
    frames: list[dict[str, Any]] = []
    batch: list[Any] = []
    batch_indices: list[int] = []
    index = 0

    def flush_batch() -> None:
        poses = detect_poses(batch)
        frames.extend(
            {
                "frame_index": frame_index,
                "time_s": round(frame_index / fps, 4),
                "pose": pose,
            }
            for frame_index, pose in zip(batch_indices, poses)
        )
        batch.clear()
        batch_indices.clear()

    try:
        while len(frames) + len(batch) < 300:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0:
                batch.append(frame)
                batch_indices.append(index)
                if len(batch) == 24:
                    flush_batch()
            index += 1
    finally:
        capture.release()
    if batch:
        flush_batch()
    return frames, {
        "source_fps": round(fps, 3),
        "stride": stride,
        "sampled_frame_count": len(frames),
        "sampled_fps": round(fps / stride, 3),
    }


def analyze_running_video(video_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Sample a continuous run, then analyze the 2D gait sequence."""
    frames, sampling = sample_pose_sequence(video_path, meta)
    fps = float(meta["fps"])
    result = analyze_running_sequence(
        frames, fps=fps, width=int(meta["width"]), height=int(meta["height"])
    )
    result["frames"] = running_display_pose_sequence(video_path, frames)
    sampling["analysis_pose_model"] = POSE_MODEL_PATH.name
    sampling["display_pose_model"] = "RTMPose-m Body7"
    result["sampling"] = sampling
    return result


def running_display_pose_sequence(
    video_path: Path,
    frames: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Use the stronger pose model for the skeleton shown over running video."""
    targets = {int(item["frame_index"]): item for item in frames if item.get("pose")}
    if not targets:
        return frames

    capture = cv2.VideoCapture(str(video_path))
    display_frames: list[dict[str, Any]] = []
    index = 0
    try:
        while targets:
            ok, frame = capture.read()
            if not ok:
                break
            source = targets.pop(index, None)
            if source is not None:
                display_frames.append({**source, "pose": running_display_pose(frame, source["pose"])})
            index += 1
    finally:
        capture.release()

    by_index = {int(item["frame_index"]): item for item in display_frames}
    return [by_index.get(int(item["frame_index"]), item) for item in frames]


def running_display_pose(frame: Any, base_pose: dict[str, Any]) -> dict[str, Any]:
    visible_points = [
        point for point in base_pose["keypoints"]
        if float(point.get("confidence", 0)) >= 0.25
    ]
    if not visible_points:
        return base_pose

    x1 = min(float(point["x"]) for point in visible_points)
    y1 = min(float(point["y"]) for point in visible_points)
    x2 = max(float(point["x"]) for point in visible_points)
    y2 = max(float(point["y"]) for point in visible_points)
    pad_x = (x2 - x1) * 0.15
    pad_y = (y2 - y1) * 0.12
    keypoints, scores = get_running_display_pose_model().pose_model(
        frame,
        bboxes=[[x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y]],
    )
    keypoints = np.asarray(keypoints, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if keypoints.size == 0:
        return base_pose
    if keypoints.ndim == 2:
        keypoints = keypoints[None, ...]
    if scores.ndim == 1:
        scores = scores[None, ...]
    best = int(np.argmax(np.sum(scores >= 0.25, axis=1)))
    pose_keypoints = [
        {
            "name": KEYPOINT_NAMES[i],
            "x": float(point[0]),
            "y": float(point[1]),
            "confidence": float(scores[best][i]),
        }
        for i, point in enumerate(keypoints[best, :, :2])
    ]
    return {"keypoints": pose_keypoints, "metrics": pose_metrics(pose_keypoints)}


def analyze_squat_video(video_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    frames, sampling = sample_pose_sequence(video_path, meta)
    result = analyze_squat_sequence(
        frames, fps=float(meta["fps"]), width=int(meta["width"]), height=int(meta["height"])
    )
    result["frames"] = running_display_pose_sequence(video_path, frames)
    sampling["analysis_pose_model"] = POSE_MODEL_PATH.name
    sampling["display_pose_model"] = "RTMPose-m Body7"
    result["sampling"] = sampling
    return result


def _pose_from_result(result) -> dict[str, Any] | None:
    if result.keypoints is None or result.boxes is None:
        return None

    keypoints_xy = result.keypoints.xy
    keypoints_conf = result.keypoints.conf
    boxes = result.boxes
    if keypoints_xy is None or keypoints_conf is None or len(keypoints_xy) == 0:
        return None

    best_index = 0
    best_area = -1.0
    areas: list[float] = []
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        areas.append(area)
        if area > best_area:
            best_index = idx
            best_area = area

    xy = keypoints_xy[best_index].tolist()
    conf = keypoints_conf[best_index].tolist()
    kp = [
        {
            "name": KEYPOINT_NAMES[i],
            "x": float(item[0]),
            "y": float(item[1]),
            "confidence": float(conf[i]),
        }
        for i, item in enumerate(xy)
    ]
    return {
        "keypoints": kp,
        "metrics": pose_metrics(kp),
        "competing_person_count": sum(area >= best_area * 0.35 for area in areas),
    }


def shooting_wrist_y(pose: dict[str, Any]) -> float | None:
    kp = pose["keypoints"]
    side = pose["metrics"].get("shooting_side")
    wrist_idx = 9 if side == "left" else 10 if side == "right" else None
    if wrist_idx is None or not visible(kp, wrist_idx):
        return None
    return kp[wrist_idx]["y"]


def shooting_wrist_point(pose: dict[str, Any]) -> tuple[float, float] | None:
    kp = pose["keypoints"]
    side = pose["metrics"].get("shooting_side")
    wrist_idx = 9 if side == "left" else 10 if side == "right" else None
    if wrist_idx is None or not visible(kp, wrist_idx):
        return None
    return point(kp, wrist_idx)


def ball_centers(detections: list[dict[str, Any]]) -> list[tuple[float, float]]:
    centers = []
    for detection in detections:
        if detection["class_name"] != "ball":
            continue
        x1, y1, x2, y2 = detection["xyxy"]
        centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
    return centers


def closest_ball_distance(
    wrist: tuple[float, float] | None,
    detections: list[dict[str, Any]],
) -> float | None:
    if wrist is None:
        return None
    centers = ball_centers(detections)
    if not centers:
        return None
    return min(math.hypot(center[0] - wrist[0], center[1] - wrist[1]) for center in centers)


def normalize_score(value: float | None, min_value: float, max_value: float, invert: bool = False) -> float:
    if value is None or max_value <= min_value:
        return 0.0
    score = (value - min_value) / (max_value - min_value)
    score = max(0.0, min(1.0, score))
    return 1.0 - score if invert else score


def fallback_frame_indices(max_index: int, release_evidence: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for item in FRAME_PLAN:
        key = item["key"]
        result[key] = {
            "frame_index": min(max_index, max(0, round(max_index * float(item["ratio"])))),
            "selection_method": "fallback_ratio",
            "confidence": 0.3 if key == "release" else 0.2,
            "evidence": release_evidence if key == "release" else "固定比例关键帧",
        }
    return result


def estimate_release_from_sampled_frames(
    sampled: list[dict[str, Any]],
    fallback: dict[str, dict[str, Any]],
    max_index: int,
) -> dict[str, dict[str, Any]]:
    useful = [item for item in sampled if item["visible"] >= 8]
    if len(useful) < 3:
        return fallback
    if (
        any(item.get("identity_break") or item.get("identity_ambiguous") for item in useful)
        or len({item.get("shooter_track_id") for item in useful if item.get("shooter_track_id") is not None}) > 1
    ):
        return fallback

    dip_pool = [
        item
        for item in useful
        if item["knee"] is not None and item["index"] <= max_index * 0.72
    ]
    if dip_pool:
        dip = min(dip_pool, key=lambda item: item["knee"])
        dip_index = dip["index"]
    else:
        dip_index = fallback["dip"]["frame_index"]

    release_candidates = [
        item
        for item in useful
        if item["wrist_y"] is not None
    ]
    if len(release_candidates) < 2:
        return fallback

    wrist_values = [item["wrist_y"] for item in release_candidates if item["wrist_y"] is not None]
    elbow_values = [item["elbow"] for item in release_candidates if item["elbow"] is not None]
    distance_values = [
        item["ball_wrist_distance"]
        for item in release_candidates
        if item["ball_wrist_distance"] is not None
    ]
    min_wrist, max_wrist = min(wrist_values), max(wrist_values)
    min_elbow = min(elbow_values) if elbow_values else 90.0
    max_elbow = max(elbow_values) if elbow_values else 180.0
    min_distance = min(distance_values) if distance_values else 0.0
    max_distance = max(distance_values) if distance_values else 1.0

    scored = []
    for position, item in enumerate(release_candidates):
        has_follow = any(later["index"] > item["index"] for later in useful)
        if not has_follow:
            continue

        next_item = release_candidates[position + 1] if position + 1 < len(release_candidates) else None
        ball_moving_away = (
            item["ball_wrist_distance"] is not None
            and next_item is not None
            and next_item["ball_wrist_distance"] is not None
            and next_item["ball_wrist_distance"] > item["ball_wrist_distance"]
        )
        wrist_score = normalize_score(item["wrist_y"], min_wrist, max_wrist, invert=True)
        elbow_score = normalize_score(item["elbow"], min_elbow, max_elbow)
        visible_score = max(0.0, min(1.0, item["visible"] / 17))
        ball_score = 0.0
        if item["ball_wrist_distance"] is not None:
            ball_score = normalize_score(item["ball_wrist_distance"], min_distance, max_distance, invert=True)
            if ball_moving_away:
                ball_score = min(1.0, ball_score + 0.2)

        score = (
            wrist_score * 0.38
            + elbow_score * 0.27
            + visible_score * 0.20
            + ball_score * 0.15
        )
        previous = release_candidates[position - 1] if position else None
        wrist_rise_score = (
            max(0.0, previous["wrist_y"] - item["wrist_y"])
            / max(max_wrist - min_wrist, 1.0)
            if previous else 0.0
        )
        score += 0.20 * wrist_rise_score
        scored.append(
            {
                **item,
                "score": score,
                "wrist_score": wrist_score,
                "elbow_score": elbow_score,
                "visible_score": visible_score,
                "ball_score": ball_score,
                "ball_moving_away": ball_moving_away,
                "wrist_rise_score": wrist_rise_score,
            }
        )

    if not scored:
        return fallback

    release = max(scored, key=lambda item: item["score"])
    if release.get("ball_wrist_distance") is None and dip_pool:
        dip_sample = min(dip_pool, key=lambda item: item["knee"])
        post_dip = [item for item in scored if item["index"] > dip_sample["index"]]
        post_dip_knees = [item["knee"] for item in post_dip if item["knee"] is not None]
        knee_span = max(post_dip_knees, default=dip_sample["knee"]) - dip_sample["knee"]
        knee_threshold = max(10.0, knee_span * 0.3)
        for position, item in enumerate(post_dip):
            later = post_dip[position + 1:position + 3]
            sustained_high_hand = any(candidate["wrist_score"] >= 0.6 for candidate in later)
            if (
                item["knee"] is not None
                and item["knee"] - dip_sample["knee"] >= knee_threshold
                and item["wrist_score"] >= 0.65
                and item["elbow_score"] >= 0.3
                and sustained_high_hand
            ):
                release = {**item, "pose_extension_onset": True}
                break
    release_index = release["index"]
    before_release = [item for item in useful if item["index"] < release_index]
    after_release = [item for item in useful if item["index"] > release_index]

    if not before_release or not after_release:
        return fallback

    dip_before_release = [
        item for item in before_release if item["knee"] is not None
    ]
    if dip_before_release:
        dip_index = min(dip_before_release, key=lambda item: item["knee"])["index"]

    setup_pool = [item for item in useful if item["index"] < dip_index]
    setup_index = setup_pool[0]["index"] if setup_pool else fallback["setup"]["frame_index"]
    follow_index = after_release[0]["index"]
    landing_index = after_release[min(len(after_release) - 1, 2)]["index"]

    indices = {
        "setup": setup_index,
        "dip": dip_index,
        "release": release_index,
        "follow_through": follow_index,
        "landing": landing_index,
    }
    if any(
        indices[earlier] >= indices[later]
        for earlier, later in zip(FRAME_KEYS, FRAME_KEYS[1:])
    ):
        return fallback

    result = {
        key: {
            "frame_index": index,
            "selection_method": "pose_trajectory_score" if key == "release" else "pose_sequence",
            "confidence": 0.5 if key != "release" else round(max(0.35, min(0.95, release["score"])), 2),
            "evidence": "根据球离手前后的骨架顺序推断",
        }
        for key, index in indices.items()
    }
    result["release"]["evidence"] = {
        "wrist_y": round(release["wrist_y"], 1) if release["wrist_y"] is not None else None,
        "elbow_angle": release["elbow"],
        "visible_keypoints": release["visible"],
        "ball_detected": release["ball_wrist_distance"] is not None,
        "ball_wrist_distance": (
            round(release["ball_wrist_distance"], 1)
            if release["ball_wrist_distance"] is not None
            else None
        ),
        "ball_moving_away": release["ball_moving_away"],
        "wrist_rise_score": round(release["wrist_rise_score"], 2),
        "pose_extension_onset": bool(release.get("pose_extension_onset")),
        "score": round(release["score"], 2),
    }
    return result


def candidate_frame_indices(video_path: Path, meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    frame_count = int(meta["frame_count"])
    max_index = max(frame_count - 1, 0)
    fallback = fallback_frame_indices(max_index, "没有看清足够多帧动作，改用固定时间点取帧")
    if frame_count < 12:
        return fallback

    sample_count = min(25, frame_count)
    sampled: list[dict[str, Any]] = []
    pending: list[tuple[int, Any]] = []
    shooter_selector = ShooterContinuitySelector()

    def analyze_pending() -> None:
        if not pending:
            return
        poses = detect_shooter_poses([frame for _, frame in pending], shooter_selector)
        for (idx, frame), pose in zip(pending, poses):
            if not pose:
                continue
            detections = detect_frame(frame)
            metrics = pose["metrics"]
            wrist = shooting_wrist_point(pose)
            sampled.append(
                {
                    "index": idx,
                    "wrist_y": shooting_wrist_y(pose),
                    "wrist": wrist,
                    "elbow": metrics.get("shooting_elbow_angle"),
                    "knee": metrics.get("min_knee_angle"),
                    "visible": metrics.get("visible_keypoints", 0),
                    "shooter_track_id": pose.get("shooter_track_id"),
                    "identity_break": pose.get("identity_break", False),
                    "identity_ambiguous": pose.get("identity_ambiguous", False),
                    "ball_count": len(ball_centers(detections)),
                    "ball_wrist_distance": closest_ball_distance(wrist, detections),
                }
            )
        pending.clear()

    capture = cv2.VideoCapture(str(video_path))
    try:
        for i in range(sample_count):
            idx = round(max_index * i / max(sample_count - 1, 1))
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, idx):
                continue
            ok, frame = capture.read()
            if not ok:
                continue
            pending.append((idx, frame))
            if len(pending) == 8:
                analyze_pending()
        analyze_pending()
    finally:
        capture.release()
    return estimate_release_from_sampled_frames(sampled, fallback, max_index)


def draw_detections(frame, detections: list[dict[str, Any]]):
    annotated = frame.copy()
    for detection in detections:
        label = detection["class_name"]
        x1, y1, x2, y2 = [int(v) for v in detection["xyxy"]]
        color = CLASS_COLORS.get(label, (255, 255, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {detection['confidence']:.2f}"
        cv2.putText(
            annotated,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def draw_pose(frame, pose: dict[str, Any] | None):
    if not pose:
        return frame
    annotated = frame.copy()
    kp = pose["keypoints"]
    line_color = (80, 220, 120)
    dot_color = (255, 230, 80)
    for a, b in SKELETON:
        if visible(kp, a) and visible(kp, b):
            cv2.line(
                annotated,
                (int(kp[a]["x"]), int(kp[a]["y"])),
                (int(kp[b]["x"]), int(kp[b]["y"])),
                line_color,
                2,
                cv2.LINE_AA,
            )
    for item in kp:
        if item["confidence"] >= 0.25:
            cv2.circle(annotated, (int(item["x"]), int(item["y"])), 4, dot_color, -1, cv2.LINE_AA)
    return annotated


def draw_p_eye_ball(frame, item: dict[str, Any] | None):
    if not item or not str(item.get("observation_type") or "").startswith("OBSERVED"):
        return frame
    bbox = p_eye_bbox(item)
    if not bbox:
        return frame
    annotated = frame.copy()
    x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
    color = (0, 220, 255)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
    cv2.putText(
        annotated,
        "P-EYE ball",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )
    return annotated


def apply_p_eye_to_keyframes(
    video_path: Path,
    frames: list[dict[str, Any]],
    result: dict[str, Any],
    fps: float,
) -> None:
    selected = {int(item["frame_index"]): item for item in result.get("track") or []}
    poses = {
        int(item["frame_index"]): product_pose(item.get("pose"))
        for item in result.get("pose_track") or []
    }
    strict_release = result.get("strict_release_frame")
    release = next((item for item in frames if item["key"] == "release"), None)
    if release is not None and strict_release is not None:
        release["frame_index"] = int(strict_release)
        release["time"] = int(strict_release) / fps if fps else 0
        release["selection_method"] = "p_eye_strict_release"
        release["confidence"] = result.get("qualification", {}).get("mean_raw_confidence")
        release["evidence"] = "P-EYE hand-ball separation plus persistent free flight"
    for keyframe in frames:
        frame_index = int(keyframe["frame_index"])
        pose = poses.get(frame_index)
        ball_item = selected.get(frame_index)
        ball_bbox = p_eye_bbox(ball_item)
        detections = [
            item for item in keyframe.get("detections", []) if item.get("class_name") != "ball"
        ]
        if ball_bbox and str(ball_item.get("observation_type") or "").startswith("OBSERVED"):
            detections.append(
                {
                    "class_name": "ball",
                    "confidence": float(
                        ball_item.get("local_fusion_score")
                        or ball_item.get("raw_confidence")
                        or 0
                    ),
                    "xyxy": ball_bbox,
                    "source": "p_eye_recovery_v3",
                }
            )
        raw_frame = read_frame(video_path, frame_index)
        keyframe["pose"] = pose
        keyframe["detections"] = detections
        keyframe["dataUrl"] = encode_jpeg(
            draw_p_eye_ball(draw_pose(raw_frame, pose), ball_item)
        )


def build_product_action_sequence(
    video_path: Path,
    meta: dict[str, Any],
    release_frame: int | None,
    evidence: DenseBallObservationEvidence,
) -> tuple[DenseBallObservationEvidence, dict[str, Any]]:
    """Run product pose only around release and attach it to review evidence."""
    fps = float(meta.get("fps") or 0)
    total = int(meta.get("frame_count") or 0)
    if release_frame is None or fps <= 0 or total <= 0:
        return evidence, {"status": "WITHHELD", "reason": "缺少可靠出手帧或视频帧率。"}

    target_indices = sorted({int(item.frame_index) for item in evidence.frames})
    if not target_indices:
        return evidence, {"status": "WITHHELD", "reason": "没有可用于回看的分析帧。"}
    target_set = set(target_indices)
    candidates_by_frame: dict[int, list[dict[str, Any]]] = {}
    batch_indices: list[int] = []
    batch_frames: list[Any] = []

    def flush_batch() -> None:
        if not batch_frames:
            return
        results = get_pose_model().predict(
            batch_frames, imgsz=640, conf=0.20, verbose=False, device=INFERENCE_DEVICE
        )
        for index, result in zip(batch_indices, results):
            candidates_by_frame[index] = pose_candidates(result)
        batch_indices.clear()
        batch_frames.clear()

    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, target_indices[0])
        for frame_index in range(target_indices[0], target_indices[-1] + 1):
            ok, frame = capture.read()
            if not ok:
                continue
            if frame_index not in target_set:
                continue
            batch_indices.append(frame_index)
            batch_frames.append(frame)
            if len(batch_frames) == 8:
                flush_batch()
        flush_batch()
    finally:
        capture.release()

    poses = select_product_shooter_poses(candidates_by_frame, target_indices, release_frame)

    frames = [
        replace(item, pose=poses.get(item.frame_index) or item.pose)
        for item in evidence.frames
    ]
    enriched = replace(evidence, frames=frames)
    original_release_frame = release_frame
    enriched, recovered_release = recover_release_from_local_flight(
        enriched, release_frame
    )
    if recovered_release is None:
        try:
            release_model, _, _ = get_release_ball_model()
            if release_model is not None:
                enriched = augment_release_window_high_resolution(
                    video_path, enriched, release_frame, release_model
                )
                enriched, recovered_release = recover_release_from_local_flight(
                    enriched, release_frame
                )
        except (cv2.error, RuntimeError):
            pass
    if recovered_release:
        release_frame = recovered_release["release_frame"]
    track = [
        {
            "frame_index": item.frame_index,
            "observation_type": "OBSERVED_PRODUCT",
            "center_x_px": item.selected_ball_observation.center_x_px,
            "center_y_px": item.selected_ball_observation.center_y_px,
        }
        for item in enriched.frames
        if item.selected_ball_observation is not None
    ]
    action = analyze_action_sequence(
        {
            "strict_release_frame": int(release_frame),
            "pose_track": [
                {"frame_index": frame_index, "pose": pose}
                for frame_index, pose in poses.items()
            ],
            "track": track,
        },
        fps,
    )
    if not poses and any(
        abs(index - release_frame) <= 3 and len(items) > 1
        for index, items in candidates_by_frame.items()
    ):
        action["reason"] = "释放帧附近有多名球员，且没有唯一明显的投篮姿态，系统拒绝猜测投手。"
    if recovered_release and action.get("status") == "AVAILABLE":
        action["release_event_status"] = "RECOVERED_STRICT_LOCAL_FLIGHT"
        action["release_recovery"] = {
            **recovered_release,
            "pose_release_frame": original_release_frame,
        }
    return enriched, action


def assess_camera_motion(
    video_path: Path, meta: dict[str, Any], action: dict[str, Any],
    evidence: DenseBallObservationEvidence,
) -> dict[str, Any]:
    """Qualify screen displacement using background features, not the shooter."""
    release = action.get("release_frame")
    total = int(meta.get("frame_count") or 0)
    unknown = {"status": "UNKNOWN", "basis": "background_feature_motion"}
    if release is None or total <= int(release) + 5:
        return unknown
    start, end = int(release), min(total - 1, int(release) + 15)
    first = read_frame(video_path, start)
    if first is None or not isinstance(first, np.ndarray):
        return unknown
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    for item in evidence.frames:
        box = (item.pose or {}).get("bbox_xyxy")
        if box and start <= item.frame_index <= end:
            x, y, right, bottom = map(int, box)
            cv2.rectangle(mask, (max(0, x - 15), max(0, y - 15)),
                          (right + 15, bottom + 15), 0, -1)
    points = cv2.goodFeaturesToTrack(gray, maxCorners=300, qualityLevel=.02,
                                   minDistance=8, mask=mask)
    if points is None or len(points) < 20:
        return unknown
    checks = []
    accumulated = np.eye(3)
    for frame in range(start + 1, end + 1):
        image = read_frame(video_path, frame)
        if image is None or image.shape != first.shape:
            return unknown
        next_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        next_points, valid, _ = cv2.calcOpticalFlowPyrLK(gray, next_gray, points, None)
        if next_points is None or valid is None:
            return unknown
        good = valid.reshape(-1).astype(bool)
        previous, current = points.reshape(-1, 2)[good], next_points.reshape(-1, 2)[good]
        if len(previous) < 20:
            return unknown
        matrix, inliers = cv2.estimateAffinePartial2D(previous, current, method=cv2.RANSAC,
                                                    ransacReprojThreshold=2.0)
        if matrix is None or inliers is None:
            return unknown
        supported = previous[inliers.reshape(-1).astype(bool)]
        height, width = gray.shape
        if (len(supported) < 20 or len(supported) / len(previous) < .6
                or np.ptp(supported[:, 0]) < width * .3
                or np.ptp(supported[:, 1]) < height * .3):
            return {**unknown, "reason": "background_motion_fit_not_supported",
                    "inlier_count": len(supported), "tracked_count": len(previous)}
        accumulated = np.vstack([matrix, [0, 0, 1]]) @ accumulated
        corners = np.float32([[[0, 0], [width, 0], [0, height], [width, height]]])
        shift = np.linalg.norm(cv2.transform(corners, accumulated[:2]) - corners, axis=2).max()
        checks.append({"frame_index": frame, "displacement_frame_fraction": round(float(shift) / max(width, height), 4),
                       "inlier_count": len(supported)})
        gray = next_gray
        points = cv2.goodFeaturesToTrack(gray, maxCorners=300, qualityLevel=.02, minDistance=8, mask=mask)
        if points is None or len(points) < 20:
            return unknown
    maximum = max(item["displacement_frame_fraction"] for item in checks)
    return {"status": "MOVING" if maximum > .005 else "STABLE", "basis": "background_feature_motion",
            "start_frame": start, "end_frame": end, "checks": checks,
            "maximum_displacement_frame_fraction": maximum}


def _motion_span(values: list[float]) -> float:
    return max(values) - min(values)


def _coherent_ball_lift(rows: list[dict[str, Any]], scale: float) -> bool:
    return all(
        following["frame_index"] - previous["frame_index"] == 1
        and math.hypot(
            following["ball_x_px"] - previous["ball_x_px"],
            following["ball_y_px"] - previous["ball_y_px"],
        ) / scale <= 0.30
        for previous, following in zip(rows, rows[1:])
    )


def pose_identity_jump(
    series: list[dict[str, Any]], start_frame: int, end_frame: int,
) -> dict[str, Any] | None:
    rows = [row for row in series if start_frame <= row["frame_index"] <= end_frame]
    for row in rows:
        if row.get("pose_identity_ambiguous"):
            return {"status": "UNSTABLE", "start_frame": row["frame_index"],
                    "end_frame": row["frame_index"], "basis": "ambiguous_shooter"}
        if row.get("pose_identity_break"):
            return {"status": "UNSTABLE", "start_frame": row["frame_index"],
                    "end_frame": row["frame_index"], "basis": "tracker_reacquired"}
    for previous, current in zip(rows, rows[1:]):
        smaller = min(previous.get("body_height_px") or 0, current.get("body_height_px") or 0)
        if (smaller < 30 or current["frame_index"] - previous["frame_index"] != 1
                or previous.get("pelvis_x_px") is None or current.get("pelvis_x_px") is None):
            continue
        sideways = abs(current["pelvis_x_px"] - previous["pelvis_x_px"]) / smaller
        size_ratio = max(previous["body_height_px"], current["body_height_px"]) / smaller
        if sideways > 1.0 or (sideways > 0.30 and size_ratio > 1.30):
            return {"status": "UNSTABLE", "start_frame": previous["frame_index"],
                    "end_frame": current["frame_index"],
                    "basis": "one_frame_pelvis_jump" if sideways > 1.0
                    else "pelvis_jump_with_body_scale_change"}
    return None


def complete_post_jump_action_segment(
    series: list[dict[str, Any]], release_frame: int, fps: float,
) -> dict[str, Any] | None:
    jump = pose_identity_jump(series, series[0]["frame_index"], release_frame) if series else None
    if not jump:
        return None
    start_frame = int(jump["end_frame"])
    rows = [item for item in series if start_frame <= item["frame_index"] <= release_frame]
    span = release_frame - start_frame + 1
    knees = [item for item in rows if item.get("knee_angle_deg") is not None]
    deepest = min(knees, key=lambda item: item["knee_angle_deg"], default=None)
    minimum_phase = max(4, round(fps * 0.15))
    if (
        span < max(12, round(fps * 0.6))
        or len(rows) / span < 0.8
        or deepest is None
        or deepest["frame_index"] - start_frame < minimum_phase
        or release_frame - deepest["frame_index"] < minimum_phase
    ):
        return None
    return {"status": "POST_JUMP_COMPLETE_ACTION", "start_frame": start_frame, "discarded_jump": jump}


def analyze_action_sequence(
    result: dict[str, Any], fps: float, frame_height_px: float | None = None,
) -> dict[str, Any]:
    release_frame = result.get("strict_release_frame")
    poses = {
        int(item["frame_index"]): action_product_pose(item.get("pose"))
        for item in result.get("pose_track") or []
    }
    pose_track_metadata = {
        int(item["frame_index"]): item.get("pose") or {}
        for item in result.get("pose_track") or []
    }
    balls = {int(item["frame_index"]): item for item in result.get("track") or []}
    if release_frame is None or not fps:
        return {"status": "WITHHELD", "reason": "缺少可靠出手帧或连续人体骨架。"}

    release_frame = int(release_frame)
    release_pose_frame = release_frame
    release_pose = poses.get(release_frame)
    if not release_pose:
        nearby = [
            (abs(frame_index - release_frame), frame_index, pose)
            for frame_index, pose in poses.items()
            if pose and abs(frame_index - release_frame) <= 3
        ]
        if not nearby:
            return {"status": "WITHHELD", "reason": "出手帧附近缺少可用人体骨架。"}
        _, release_pose_frame, release_pose = min(nearby)
        # Preserve the ball event frame while borrowing only the nearest observed
        # pose for action-side and joint measurements.
        poses[release_frame] = release_pose
    side = release_pose["metrics"].get("shooting_side") or "left"

    def joint_angle(pose: dict[str, Any], names: tuple[str, str, str]) -> float | None:
        points = {item["name"]: item for item in pose["keypoints"]}
        if not all(points.get(name, {}).get("confidence", 0) >= 0.25 for name in names):
            return None
        xy = [(points[name]["x"], points[name]["y"]) for name in names]
        return round(angle(*xy), 1)

    def reliable(points: dict[str, Any], name: str) -> dict[str, Any] | None:
        item = points.get(name)
        return item if item and item.get("confidence", 0) >= 0.25 else None

    # Keep enough lead-in to compare when the ball starts rising with when the
    # lower body starts loading. Twenty-four frames missed that start before.
    # Keep a longer tail for landing observation. Existing release and
    # follow-through rules below retain their shorter windows so walking away
    # after the shot cannot be mistaken for shot-phase drift.
    start, end = max(0, release_frame - 30), release_frame + 30
    series = []
    for frame_index in range(start, end + 1):
        pose = poses.get(frame_index)
        if not pose:
            continue
        metrics = pose["metrics"]
        points = {item["name"]: item for item in pose["keypoints"]}
        knees = [
            joint_angle(pose, (f"{leg}_hip", f"{leg}_knee", f"{leg}_ankle"))
            for leg in ("left", "right")
        ]
        knees = [value for value in knees if value is not None]
        fixed_elbow = joint_angle(
            pose, (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
        )
        hips = [reliable(points, "left_hip"), reliable(points, "right_hip")]
        ankles = [reliable(points, "left_ankle"), reliable(points, "right_ankle")]
        hips_by_side = {
            leg: joint_angle(pose, (f"{leg}_shoulder", f"{leg}_hip", f"{leg}_knee"))
            for leg in ("left", "right")
        }
        hip_angles = [value for value in hips_by_side.values() if value is not None]
        nose = reliable(points, "nose")
        wrist = reliable(points, f"{side}_wrist")
        shoulder = reliable(points, f"{side}_shoulder")
        wrists = [reliable(points, f"{item}_wrist") for item in ("left", "right")]
        shoulders = [reliable(points, f"{item}_shoulder") for item in ("left", "right")]
        pelvis_x = sum(item["x"] for item in hips) / 2 if all(hips) else None
        pelvis_y = sum(item["y"] for item in hips) / 2 if all(hips) else None
        ankle_y = sum(item["y"] for item in ankles) / 2 if all(ankles) else None
        body_height = abs(ankle_y - nose["y"]) if ankle_y is not None and nose else None
        ball = balls.get(frame_index)
        direct_ball = ball and str(ball.get("observation_type") or "").startswith("OBSERVED")
        series.append({
            "frame_index": frame_index,
            "time_s": frame_index / fps,
            "pose_identity_break": bool(pose_track_metadata.get(frame_index, {}).get("identity_break")),
            "pose_identity_ambiguous": bool(pose_track_metadata.get(frame_index, {}).get("identity_ambiguous")),
            "elbow_angle_deg": fixed_elbow if fixed_elbow is not None else metrics.get("shooting_elbow_angle"),
            "knee_angle_deg": round(sum(knees) / len(knees), 1) if knees else metrics.get("min_knee_angle"),
            "hip_angle_deg": round(sum(hip_angles) / len(hip_angles), 1) if hip_angles else None,
            "torso_lean_deg": metrics.get("torso_lean_deg"),
            "pelvis_x_px": pelvis_x,
            "pelvis_y_px": pelvis_y,
            "ankle_y_px": ankle_y,
            "stance_width_px": abs(ankles[0]["x"] - ankles[1]["x"]) if all(ankles) else None,
            "body_height_px": body_height,
            "nose_x_px": nose["x"] if nose else None,
            "shooting_shoulder_y_px": shoulder["y"] if shoulder else None,
            "ball_x_px": float(ball["center_x_px"]) if direct_ball else None,
            "ball_y_px": float(ball["center_y_px"]) if direct_ball else None,
            "wrist_above_shoulder": wrist["y"] < shoulder["y"] if wrist and shoulder else None,
            "both_wrists_above_shoulders": (
                all(wrists) and all(shoulders)
                and all(hand["y"] < joint["y"] for hand, joint in zip(wrists, shoulders))
            ) if all(wrists) and all(shoulders) else None,
        })
    analysis_segment = complete_post_jump_action_segment(series, release_frame, fps)
    if analysis_segment:
        series = [item for item in series if item["frame_index"] >= analysis_segment["start_frame"]]
    if len(series) < 12:
        return {"status":"WITHHELD", "reason":"球离手前后看清的动作少于 12 帧，暂时无法分析。"}

    pre_release = [item for item in series if item["frame_index"] <= release_frame]
    deepest = min(
        (item for item in pre_release if item["knee_angle_deg"] is not None),
        key=lambda item: item["knee_angle_deg"],
        default=None,
    )

    descent_onset = pre_release[0]["frame_index"]
    for current, third_next in zip(pre_release, pre_release[3:]):
        if (
            current["knee_angle_deg"] is not None
            and third_next["knee_angle_deg"] is not None
            and current["knee_angle_deg"] - third_next["knee_angle_deg"] >= 3.0
        ):
            descent_onset = current["frame_index"]
            break

    def peak_extension(metric: str) -> dict[str, Any] | None:
        candidates = []
        for previous, item, following in zip(series, series[1:], series[2:]):
            # The coaching timing is the upward drive into release.  Searching
            # the full follow-through can mistake a later arm recovery for the
            # shot's main elbow extension (observed on clip 010).
            if not deepest or not (
                deepest["frame_index"] <= item["frame_index"] <= release_frame + 1
            ):
                continue
            if previous[metric] is None or following[metric] is None:
                continue
            candidates.append({
                "frame_index": item["frame_index"],
                "relative_to_release_ms": round(
                    (item["frame_index"] - release_frame) * 1000 / fps
                ),
                "angular_speed_deg_s": round(
                    (following[metric] - previous[metric]) * fps / 2, 1
                ),
            })
        return max(candidates, key=lambda item: item["angular_speed_deg_s"], default=None)

    keypoints = {item["name"]: item for item in release_pose["keypoints"]}
    wrist = keypoints.get(f"{side}_wrist")
    nose = keypoints.get("nose")
    ankles = [keypoints.get("left_ankle"), keypoints.get("right_ankle")]
    body_height = None
    if nose and all(ankles):
        body_height = abs(sum(item["y"] for item in ankles) / 2 - nose["y"])

    hand_ball = None
    ball = balls.get(release_frame)
    if wrist and ball and body_height and body_height > 1:
        distance = math.hypot(
            float(ball["center_x_px"]) - wrist["x"],
            float(ball["center_y_px"]) - wrist["y"],
        )
        hand_ball = round(distance / body_height, 3)
    side_reliability = {"status": "UNCERTAIN", "basis": "release_ball_proximity_not_distinct"}
    if ball and body_height and body_height > 1:
        wrist_distances = {}
        for candidate_side in ("left", "right"):
            candidate_wrist = keypoints.get(f"{candidate_side}_wrist")
            if candidate_wrist and candidate_wrist.get("confidence", 0) >= 0.25:
                wrist_distances[candidate_side] = math.hypot(
                    float(ball["center_x_px"]) - candidate_wrist["x"],
                    float(ball["center_y_px"]) - candidate_wrist["y"],
                ) / body_height
        if len(wrist_distances) == 2:
            ordered_sides = sorted(wrist_distances, key=wrist_distances.get)
            margin = wrist_distances[ordered_sides[1]] - wrist_distances[ordered_sides[0]]
            if ordered_sides[0] == side and margin >= 0.05:
                side_reliability = {
                    "status": "SUPPORTED",
                    "basis": "selected_wrist_closer_to_release_ball",
                    "distance_margin_body_heights": round(margin, 3),
                }

    elbow_peak = peak_extension("elbow_angle_deg")
    knee_peak = peak_extension("knee_angle_deg")
    hip_peak = peak_extension("hip_angle_deg")
    deepest_frame = deepest["frame_index"] if deepest else release_frame
    release_sample = next(item for item in series if item["frame_index"] == release_frame)
    body_heights = [item["body_height_px"] for item in series if item["body_height_px"] and item["body_height_px"] > 1]
    scale = statistics.median(body_heights) if body_heights else None
    pelvis_apex = min(
        (item for item in series if item["pelvis_y_px"] is not None),
        key=lambda item: item["pelvis_y_px"],
        default=None,
    )
    deepest_sample = next((item for item in series if item["frame_index"] == deepest_frame), None)
    early_hand_set_sequence = None
    loading_pose_rows = [
        item for item in series
        if descent_onset <= item["frame_index"] <= deepest_frame
        and item["knee_angle_deg"] is not None
        and item["both_wrists_above_shoulders"] is not None
    ]
    if deepest_sample and len(loading_pose_rows) >= 6:
        high_run = next((
            window for window in (
                loading_pose_rows[index:index + 3]
                for index in range(max(0, len(loading_pose_rows) - 2))
            )
            if len(window) == 3
            and window[-1]["frame_index"] - window[0]["frame_index"] <= 3
            and all(item["both_wrists_above_shoulders"] for item in window)
        ), None)
        knee_bend = (
            statistics.median(item["knee_angle_deg"] for item in high_run)
            - deepest_sample["knee_angle_deg"]
            if high_run and deepest_sample["knee_angle_deg"] is not None else None
        )
        subject_height_fraction = (
            scale / frame_height_px if scale and frame_height_px and frame_height_px > 0 else None
        )
        potential = high_run is not None and knee_bend is not None and knee_bend >= 15
        too_distant = potential and subject_height_fraction is not None and subject_height_fraction < 0.16
        flagged = potential and not too_distant
        early_hand_set_sequence = {
            "status": "WITHHELD" if too_distant else "FLAGGED" if flagged else "OBSERVED",
            "classification": (
                "subject_too_small_for_hand_loading_order" if too_distant
                else "hands_high_before_continued_dip" if flagged
                else "no_supported_early_high_hand_set"
            ),
            "evidence_frame_count": len(loading_pose_rows),
            "basis": "both_wrists_above_shoulders_then_knee_loading",
        }
        if flagged:
            early_hand_set_sequence.update({
                "high_set_start_frame": high_run[0]["frame_index"],
                "high_set_end_frame": high_run[-1]["frame_index"],
                "continued_loading_end_frame": deepest_frame,
                "knee_bend_deg": round(knee_bend, 1),
            })
    loading_to_release = [
        item for item in series if deepest_frame <= item["frame_index"] <= release_frame
    ]
    high_hand_preparation = None
    if deepest_sample and deepest_sample.get("knee_angle_deg") is not None:
        minimum_knee = deepest_sample["knee_angle_deg"]
        runs = []
        run = []
        for item in series:
            high_and_flexed = (item.get("both_wrists_above_shoulders") is True
                               and item.get("knee_angle_deg") is not None
                               and item["knee_angle_deg"] <= minimum_knee + 10)
            if not high_and_flexed or (run and item["frame_index"] != run[-1]["frame_index"] + 1):
                if run:
                    runs.append(run)
                run = []
            if high_and_flexed:
                run.append(item)
        if run:
            runs.append(run)
        preparation = next((run for run in runs if len(run) >= 6
                            and run[0]["frame_index"] <= deepest_frame + 3
                            and run[-1]["frame_index"] >= deepest_frame), None)
        if preparation:
            extension = next((item for item in series
                              if item["frame_index"] > preparation[-1]["frame_index"]
                              and item.get("knee_angle_deg") is not None
                              and item["knee_angle_deg"] >= minimum_knee + 15), None)
            if extension:
                high_hand_preparation = {
                    "status": "OBSERVED", "basis": "visible_wrists_and_knee_preparation_not_ball_release",
                    "start_frame": preparation[0]["frame_index"],
                    "end_frame": preparation[-1]["frame_index"],
                    "extension_frame": extension["frame_index"],
                    "minimum_knee_angle_deg": minimum_knee,
                    "sample_count": len(preparation),
                }
    elbow_start = min(
        (item for item in loading_to_release if item["elbow_angle_deg"] is not None),
        key=lambda item: item["elbow_angle_deg"],
        default=None,
    )
    knee_extension = (
        release_sample["knee_angle_deg"] - deepest["knee_angle_deg"]
        if deepest and release_sample["knee_angle_deg"] is not None else None
    )
    elbow_extension = (
        release_sample["elbow_angle_deg"] - elbow_start["elbow_angle_deg"]
        if elbow_start and release_sample["elbow_angle_deg"] is not None else None
    )
    torso_change = (
        release_sample["torso_lean_deg"] - deepest_sample["torso_lean_deg"]
        if deepest_sample and release_sample["torso_lean_deg"] is not None
        and deepest_sample["torso_lean_deg"] is not None else None
    )
    follow_samples = [
        item for item in series
        if release_frame + 3 <= item["frame_index"] <= release_frame + 9
        and item["wrist_above_shoulder"] is not None
        and item["elbow_angle_deg"] is not None
    ]
    follow_through = ({
        "sample_count": len(follow_samples),
        "window_ms": [round(3000 / fps), round(9000 / fps)],
        "wrist_above_shoulder_fraction": round(
            sum(item["wrist_above_shoulder"] for item in follow_samples) / len(follow_samples), 2
        ),
        "median_elbow_angle_deg": round(
            statistics.median(item["elbow_angle_deg"] for item in follow_samples), 1
        ),
    } if len(follow_samples) >= 4 else None)
    body_sway = (
        abs(release_sample["pelvis_x_px"] - deepest_sample["pelvis_x_px"]) / scale
        if scale and deepest_sample and release_sample["pelvis_x_px"] is not None and deepest_sample["pelvis_x_px"] is not None
        else None
    )

    # Pilot observations for additional single-shot coaching rules.  These are
    # expressed in body-height units and temporal relationships so the UI does
    # not rely on one fixed pixel threshold across camera distances.
    post_release_rows = [
        item for item in series
        if release_frame <= item["frame_index"] <= release_frame + 9
    ]
    post_release_elbows = [
        item for item in post_release_rows if item["elbow_angle_deg"] is not None
    ]
    post_release_elbow_extension = None
    if release_sample["elbow_angle_deg"] is not None and len(post_release_elbows) >= 4:
        max_elbow = max(post_release_elbows, key=lambda item: item["elbow_angle_deg"])
        continued_extension = max_elbow["elbow_angle_deg"] - release_sample["elbow_angle_deg"]
        post_release_elbow_extension = {
            "status": (
                "FLAGGED"
                if release_sample["elbow_angle_deg"] < 150.0 and continued_extension < 8.0
                else "OBSERVED"
            ),
            "release_angle_deg": round(release_sample["elbow_angle_deg"], 1),
            "max_follow_angle_deg": round(max_elbow["elbow_angle_deg"], 1),
            "continued_extension_deg": round(continued_extension, 1),
            "max_extension_frame": max_elbow["frame_index"],
            "sample_count": len(post_release_elbows),
            "basis": "release_to_300ms_elbow_extension",
        }

    post_release_lateral_drift = None
    post_pelvis = [
        item for item in series
        if release_frame <= item["frame_index"] <= release_frame + 15
        and item["pelvis_x_px"] is not None
    ]
    if scale and len(post_pelvis) >= 6:
        origin_x = release_sample["pelvis_x_px"]
        if origin_x is not None:
            furthest = max(post_pelvis, key=lambda item: abs(item["pelvis_x_px"] - origin_x))
            drift = abs(furthest["pelvis_x_px"] - origin_x) / scale
            post_release_lateral_drift = {
                "status": "FLAGGED" if drift >= 0.08 else "OBSERVED",
                "body_heights": round(drift, 3),
                "start_frame": release_frame,
                "end_frame": furthest["frame_index"],
                "sample_count": len(post_pelvis),
                "basis": "post_release_pelvis_displacement_not_landing_claim",
            }

    landing_observation = None
    ground_reference_rows = [
        item for item in series
        if item["frame_index"] <= (deepest_frame if deepest else release_frame - 3)
        and item["ankle_y_px"] is not None
        and item["pelvis_x_px"] is not None
        and item["body_height_px"] is not None
        and item["body_height_px"] > 1
    ]
    landing_search_rows = [
        item for item in series
        if release_frame <= item["frame_index"] <= release_frame + 30
        and item["ankle_y_px"] is not None
        and item["pelvis_x_px"] is not None
    ]
    if len(ground_reference_rows) >= 5 and len(landing_search_rows) >= 12:
        ground_y = statistics.median(item["ankle_y_px"] for item in ground_reference_rows)
        landing_scale = statistics.median(item["body_height_px"] for item in ground_reference_rows)
        takeoff_x = statistics.median(item["pelvis_x_px"] for item in ground_reference_rows[-5:])
        airborne_peak = min(landing_search_rows, key=lambda item: item["ankle_y_px"])
        foot_lift = (ground_y - airborne_peak["ankle_y_px"]) / landing_scale
        landing_row = next((
            item for item in landing_search_rows
            if item["frame_index"] > airborne_peak["frame_index"]
            and item["ankle_y_px"] >= ground_y - 0.02 * landing_scale
        ), None)
        stable_rows = [
            item for item in landing_search_rows
            if landing_row
            and landing_row["frame_index"] <= item["frame_index"] <= landing_row["frame_index"] + 6
        ]
        stable_span = stable_rows[-1]["frame_index"] - stable_rows[0]["frame_index"] if stable_rows else 0
        if foot_lift >= 0.03 and landing_row and len(stable_rows) >= 5 and stable_span >= 5:
            landing_x = statistics.median(item["pelvis_x_px"] for item in stable_rows)
            landing_range = max(item["pelvis_x_px"] for item in stable_rows) - min(
                item["pelvis_x_px"] for item in stable_rows
            )
            landing_observation = {
                "status": "AVAILABLE",
                "classification": (
                    "VISIBLE_LATERAL_DISPLACEMENT"
                    if abs(landing_x - takeoff_x) / landing_scale >= 0.10
                    or landing_range / landing_scale >= 0.08
                    else "STABLE_IN_VISIBLE_WINDOW"
                ),
                "airborne_peak_frame": airborne_peak["frame_index"],
                "landing_frame": landing_row["frame_index"],
                "stable_window_end_frame": stable_rows[-1]["frame_index"],
                "foot_lift_body_heights": round(foot_lift, 3),
                "takeoff_to_landing_lateral_body_heights": round(
                    abs(landing_x - takeoff_x) / landing_scale, 3
                ),
                "post_contact_lateral_range_body_heights": round(
                    landing_range / landing_scale, 3
                ),
                "basis": "ankle_ground_return_plus_post_contact_pelvis_window",
                "interpretation_limit": "只描述画面中的起跳到落地位置与接地后短窗口，不推断伤病风险。",
            }
        else:
            landing_observation = {
                "status": "WITHHELD",
                "reason": "未同时看清起跳、双脚回到地面附近和接地后稳定窗口。",
                "basis": "landing_event_or_post_contact_window_missing",
            }

    pre_release_motion_pause = None
    drive_rows = [
        item for item in series
        if deepest_frame <= item["frame_index"] <= release_frame
        and item["pelvis_y_px"] is not None
        and item["knee_angle_deg"] is not None
        and item["elbow_angle_deg"] is not None
    ]
    pause_window_rows = max(4, int(math.ceil(fps * 0.10)) + 1)
    if scale and len(drive_rows) >= pause_window_rows + 2:
        pause_candidate = None
        for offset in range(0, len(drive_rows) - pause_window_rows + 1):
            window = drive_rows[offset:offset + pause_window_rows]
            first, last = window[0], window[-1]
            if last["frame_index"] > release_frame - 2:
                continue
            start_of_drive = drive_rows[0]
            prior_rise = (start_of_drive["pelvis_y_px"] - first["pelvis_y_px"]) / scale
            prior_knee_extension = first["knee_angle_deg"] - start_of_drive["knee_angle_deg"]
            if first["frame_index"] < deepest_frame + 3 or (prior_rise < 0.03 and prior_knee_extension < 5.0):
                continue
            pelvis_rise = (first["pelvis_y_px"] - last["pelvis_y_px"]) / scale
            pelvis_motion = _motion_span([item["pelvis_y_px"] for item in window]) / scale
            knee_motion = _motion_span([item["knee_angle_deg"] for item in window])
            elbow_motion = _motion_span([item["elbow_angle_deg"] for item in window])
            later = drive_rows[offset + pause_window_rows - 1:]
            later_pelvis_rise = (
                (last["pelvis_y_px"] - min(item["pelvis_y_px"] for item in later)) / scale
            )
            later_knee = max(item["knee_angle_deg"] for item in later) - last["knee_angle_deg"]
            later_elbow = max(item["elbow_angle_deg"] for item in later) - last["elbow_angle_deg"]
            resumed = max(later_pelvis_rise / 0.04, later_knee / 10.0, later_elbow / 10.0)
            if (
                pelvis_motion <= 0.025
                and knee_motion <= 4.0
                and elbow_motion <= 4.0
                and resumed >= 1.0
            ):
                pause_candidate = {
                    "status": "FLAGGED",
                    "start_frame": first["frame_index"],
                    "end_frame": last["frame_index"],
                    "duration_ms": round((last["time_s"] - first["time_s"]) * 1000),
                    "pelvis_motion_body_heights": round(pelvis_rise, 3),
                    "knee_motion_deg": round(knee_motion, 1),
                    "elbow_motion_deg": round(elbow_motion, 1),
                    "basis": "coordinated_low_motion_then_resumed_drive",
                }
                break
        pre_release_motion_pause = pause_candidate or {
            "status": "OBSERVED",
            "basis": "no_sustained_pre_release_pause",
        }

    late_ball_lift_sequence = None
    borderline_far_late_ball = None
    ball_drive_rows = [
        item for item in drive_rows
        if item["ball_y_px"] is not None
    ]
    if scale and len(ball_drive_rows) >= 6:
        base = ball_drive_rows[0]
        base_relative = base["ball_y_px"] - base["pelvis_y_px"]
        for index, item in enumerate(ball_drive_rows[:-2]):
            body_rise = (base["pelvis_y_px"] - item["pelvis_y_px"]) / scale
            relative = item["ball_y_px"] - item["pelvis_y_px"]
            ball_lift_with_body = (base_relative - relative) / scale
            later_rows = ball_drive_rows[index + 2:]
            if not later_rows:
                continue
            highest_later = min(
                later_rows,
                key=lambda row: row["ball_y_px"] - row["pelvis_y_px"],
            )
            later_lift = (
                relative - (highest_later["ball_y_px"] - highest_later["pelvis_y_px"])
            ) / scale
            ball_still_low = (
                item["shooting_shoulder_y_px"] is not None
                and item["ball_y_px"] > item["shooting_shoulder_y_px"]
            )
            lift_rows = [
                row for row in ball_drive_rows
                if item["frame_index"] <= row["frame_index"] <= highest_later["frame_index"]
            ]
            continuous_lift = _coherent_ball_lift(lift_rows, scale)
            relative_lag = body_rise - max(ball_lift_with_body, 0.0)
            subject_height_fraction = (
                scale / frame_height_px if frame_height_px and frame_height_px > 0 else None
            )
            if (
                subject_height_fraction is not None
                and subject_height_fraction < 0.16
                and body_rise >= 0.05
                and 0.0 <= ball_lift_with_body <= 0.03
                and relative_lag >= 0.025
                and later_lift >= 0.10
                and continuous_lift
            ):
                borderline_far_late_ball = {
                    "status": "WITHHELD",
                    "reason": "subject_too_small_for_borderline_ball_body_delay",
                    "evidence_frame_count": len(ball_drive_rows),
                    "subject_height_frame_fraction": round(subject_height_fraction, 3),
                }
            if body_rise >= 0.10 and ball_still_low and ball_lift_with_body <= 0.04 and later_lift >= 0.10 and continuous_lift:
                late_ball_lift_sequence = {
                    "status": "FLAGGED",
                    "start_frame": base["frame_index"],
                    "body_rise_frame": item["frame_index"],
                    "ball_catch_up_frame": highest_later["frame_index"],
                    "body_rise_body_heights": round(body_rise, 3),
                    "later_ball_lift_body_heights": round(later_lift, 3),
                    "evidence_frame_count": len(ball_drive_rows),
                    "basis": "direct_ball_relative_to_pelvis_during_upward_drive",
                }
                break
        if late_ball_lift_sequence is None:
            late_ball_lift_sequence = borderline_far_late_ball or {
                "status": "OBSERVED",
                "evidence_frame_count": len(ball_drive_rows),
                "basis": "no_clear_body_first_ball_late_sequence",
            }

    pre_release_ball_path = None
    path_rows = [
        item for item in pre_release
        if descent_onset <= item["frame_index"] <= release_frame
        and item["ball_x_px"] is not None
        and item["ball_y_px"] is not None
        and item["pelvis_x_px"] is not None
        and item["pelvis_y_px"] is not None
        and item["body_height_px"] and item["body_height_px"] > 1
    ]
    if len(path_rows) >= 6:
        points = [
            (
                (item["ball_x_px"] - item["pelvis_x_px"]) / item["body_height_px"],
                (item["ball_y_px"] - item["pelvis_y_px"]) / item["body_height_px"],
            )
            for item in path_rows
        ]
        x1, y1 = points[0]
        x2, y2 = points[-1]
        path_span = math.hypot(x2 - x1, y2 - y1)
        if path_span >= 0.12:
            deviations = [
                abs((x2 - x1) * (y1 - y) - (x1 - x) * (y2 - y1)) / path_span
                for x, y in points
            ]
            max_index = max(range(len(deviations)), key=deviations.__getitem__)
            max_deviation = deviations[max_index]
            pre_release_ball_path = {
                "status": "FLAGGED" if max_deviation >= 0.10 else "OBSERVED",
                "start_frame": path_rows[0]["frame_index"],
                "end_frame": path_rows[-1]["frame_index"],
                "furthest_frame": path_rows[max_index]["frame_index"],
                "cross_track_deviation_body_heights": round(max_deviation, 3),
                "path_span_body_heights": round(path_span, 3),
                "evidence_frame_count": len(path_rows),
                "basis": "direct_ball_body_relative_cross_track_deviation",
            }
    release_height = (
        (release_sample["ankle_y_px"] - release_sample["ball_y_px"]) / scale
        if scale and release_sample["ankle_y_px"] is not None and release_sample["ball_y_px"] is not None
        else None
    )
    pre_ball_y = [
        item["ball_y_px"] for item in pre_release
        if descent_onset <= item["frame_index"] <= release_frame and item["ball_y_px"] is not None
    ]
    ball_lift = (
        (max(pre_ball_y) - release_sample["ball_y_px"]) / scale
        if scale and pre_ball_y and release_sample["ball_y_px"] is not None
        else None
    )
    ball_loading_sequence = None
    if scale and deepest_sample and deepest_frame > descent_onset:
        loading_ball = [
            item for item in pre_release
            if item["frame_index"] <= deepest_frame
            and item["ball_y_px"] is not None
            and item["pelvis_y_px"] is not None
        ]
        before_descent = [item for item in loading_ball if item["frame_index"] <= descent_onset]
        during_descent = [item for item in loading_ball if descent_onset <= item["frame_index"] <= deepest_frame]
        if len(before_descent) >= 4 and len(during_descent) >= 4:
            relative = lambda item: item["ball_y_px"] - item["pelvis_y_px"]
            high_before_descent = min(before_descent, key=relative)
            before_high = [item for item in before_descent if item["frame_index"] < high_before_descent["frame_index"]]
            early_start = next((
                item for item in before_high
                if (relative(item) - relative(high_before_descent)) / scale >= 0.12
            ), before_descent[0])
            lowest_during_descent = max(during_descent, key=relative)
            early_lift = (relative(early_start) - relative(high_before_descent)) / scale
            downward_return = (relative(lowest_during_descent) - relative(high_before_descent)) / scale
            onset_knee = next((
                item["knee_angle_deg"] for item in reversed(before_descent)
                if item["frame_index"] <= descent_onset and item["knee_angle_deg"] is not None
            ), None)
            knee_bend = (
                onset_knee - deepest_sample["knee_angle_deg"]
                if onset_knee is not None and deepest_sample["knee_angle_deg"] is not None else None
            )
            flagged = (
                early_start["frame_index"] < high_before_descent["frame_index"]
                and early_lift >= 0.12
                and downward_return >= 0.08
                and onset_knee is not None and onset_knee >= 160
                and knee_bend is not None and knee_bend >= 15
            )
            release_flight = [
                item for item in series
                if release_frame <= item["frame_index"] <= release_frame + 8
                and item["ball_x_px"] is not None
            ]
            flight_dx = (
                release_flight[-1]["ball_x_px"] - release_flight[0]["ball_x_px"]
                if len(release_flight) >= 3 else 0
            )
            head_path = None
            if abs(flight_dx) >= scale * 0.05:
                forward_sign = 1 if flight_dx > 0 else -1
                behind_samples = [
                    (
                        -((item["ball_x_px"] - item["nose_x_px"]) * forward_sign) / scale,
                        item,
                    )
                    for item in during_descent
                    if item["ball_x_px"] is not None and item["nose_x_px"] is not None
                ]
                if behind_samples:
                    behind_amount, furthest_behind = max(behind_samples, key=lambda pair: pair[0])
                    if behind_amount >= 0.08:
                        head_path = {
                            "status": "FLAGGED",
                            "start_frame": min(descent_onset + 1, deepest_frame),
                            "end_frame": deepest_frame,
                            "furthest_frame": furthest_behind["frame_index"],
                            "behind_head_body_heights": round(behind_amount, 3),
                        }
            ball_loading_sequence = {
                "status": "FLAGGED" if flagged else "OBSERVED",
                "classification": "early_ball_set_then_dip" if flagged else "continuous_or_inconclusive",
                "early_lift": {
                    "start_frame": early_start["frame_index"],
                    "end_frame": high_before_descent["frame_index"],
                    "body_heights": round(early_lift, 3),
                },
                "continued_loading": {
                    "start_frame": min(descent_onset + 1, deepest_frame),
                    "end_frame": deepest_frame,
                    "ball_downward_return_body_heights": round(downward_return, 3),
                    "knee_bend_deg": round(knee_bend, 1) if knee_bend is not None else None,
                },
                "evidence_frame_count": len(loading_ball),
                "basis": "direct_ball_relative_to_pelvis_and_knee_sequence",
                "head_path": head_path,
            } if (not flagged or (
                high_before_descent["shooting_shoulder_y_px"] is not None
                and high_before_descent["ball_y_px"] <= high_before_descent["shooting_shoulder_y_px"]
            )) else None
        elif len(during_descent) >= 8:
            covered = {item["frame_index"] for item in during_descent}
            window = deepest_frame - descent_onset + 1
            if (
                min(covered) <= descent_onset + 2
                and max(covered) >= deepest_frame - 1
                and len(covered) / window >= 0.8
            ):
                first_relative = during_descent[0]["ball_y_px"] - during_descent[0]["pelvis_y_px"]
                highest_relative = first_relative
                reversed_after_lift = False
                for item in during_descent[1:]:
                    relative = item["ball_y_px"] - item["pelvis_y_px"]
                    highest_relative = min(highest_relative, relative)
                    if (
                        (first_relative - highest_relative) / scale >= 0.12
                        and (relative - highest_relative) / scale >= 0.08
                    ):
                        reversed_after_lift = True
                        break
                if not reversed_after_lift:
                    ball_loading_sequence = {
                        "status": "OBSERVED",
                        "classification": "no_reversal_in_visible_loading_window",
                        "start_frame": descent_onset,
                        "end_frame": deepest_frame,
                        "evidence_frame_count": len(during_descent),
                        "basis": "direct_ball_relative_to_pelvis_during_loading",
                    }
    phases = [phase for phase in [
        {"key": "loading", "label": "下蹲", "start_frame": descent_onset, "end_frame": deepest_frame},
        {"key": "upward_drive", "label": "起身", "start_frame": deepest_frame, "end_frame": release_frame - 1},
        {"key": "release", "label": "球离手", "start_frame": release_frame, "end_frame": release_frame + 2},
        {"key": "follow_through", "label": "随挥", "start_frame": release_frame + 3, "end_frame": min(release_frame + 15, end)},
    ] if (
        phase["start_frame"] <= phase["end_frame"]
        and (phase["key"] != "upward_drive" or phase["start_frame"] < phase["end_frame"])
    )]
    identity_jump = pose_identity_jump(series, min(descent_onset, deepest_frame), release_frame)
    action = {
        "status": "AVAILABLE",
        "scope": "phase_aligned_2d_action_facts",
        "release_frame": release_frame,
        "release_pose_frame": release_pose_frame,
        "release_pose_frame_offset": release_pose_frame - release_frame,
        "shooting_side": side,
        "shooting_side_reliability": side_reliability,
        "pose_coverage": f"{len(series)}/{end - start + 1}",
        "subject_height_frame_fraction": (
            round(scale / frame_height_px, 3)
            if scale and frame_height_px and frame_height_px > 0 else None
        ),
        "pose_identity_continuity": identity_jump,
        "analysis_segment": analysis_segment,
        "phases": phases,
        "deepest_knee_bend": ({
            "frame_index": deepest["frame_index"],
            "relative_to_release_ms": round(
                (deepest["frame_index"] - release_frame) * 1000 / fps
            ),
            "angle_deg": deepest["knee_angle_deg"],
        } if deepest else None),
        "release_elbow_angle_deg": release_pose["metrics"].get("shooting_elbow_angle"),
        "release_torso_lean_deg": release_pose["metrics"].get("torso_lean_deg"),
        "peak_knee_extension": knee_peak,
        "peak_hip_extension": hip_peak,
        "peak_elbow_extension": elbow_peak,
        "knee_to_elbow_peak_ms": (
            elbow_peak["relative_to_release_ms"] - knee_peak["relative_to_release_ms"]
            if elbow_peak and knee_peak else None
        ),
        "hand_ball_distance_body_heights_at_release": hand_ball,
        "release_height_body_heights": round(release_height, 3) if release_height is not None else None,
        "ball_lift_body_heights": round(ball_lift, 3) if ball_lift is not None else None,
        "ball_loading_sequence": ball_loading_sequence,
        "early_hand_set_sequence": early_hand_set_sequence,
        "high_hand_preparation": high_hand_preparation,
        "pelvis_apex": ({
            "frame_index": pelvis_apex["frame_index"],
            "relative_to_release_ms": round((pelvis_apex["frame_index"] - release_frame) * 1000 / fps),
        } if pelvis_apex else None),
        "loading_to_release_pelvis_sway_body_heights": round(body_sway, 3) if body_sway is not None else None,
        "loading_to_release_motion": {
            "knee_extension_deg": round(knee_extension, 1) if knee_extension is not None else None,
            "elbow_extension_deg": round(elbow_extension, 1) if elbow_extension is not None else None,
        },
        "loading_to_release_torso_lean_change_deg": round(torso_change, 1) if torso_change is not None else None,
        "follow_through_arm_evidence": follow_through,
        "post_release_elbow_extension": post_release_elbow_extension,
        "post_release_lateral_drift": post_release_lateral_drift,
        "landing_observation": landing_observation,
        "pre_release_motion_pause": pre_release_motion_pause,
        "late_ball_lift_sequence": late_ball_lift_sequence,
        "pre_release_ball_path": pre_release_ball_path,
        "evidence_basis": [
            "release_conditions",
            "posture_and_vertical_alignment",
            "upper_lower_limb_coordination",
            "within_shooter_consistency",
        ],
        "series": series,
        "interpretation_limit": "这里只描述画面中看到的动作先后关系，不直接给动作打分。",
    }
    action["coordination_v2"] = build_coordination_v2(action, fps)
    return action


def build_coordination_v2(action: dict[str, Any], fps: float) -> dict[str, Any]:
    """Organize existing 2D facts into one evidence-gated whole-body timeline."""
    series = action.get("series") or []
    phases = [dict(item) for item in action.get("phases") or []]
    loading_start = next((item["start_frame"] for item in phases if item["key"] == "loading"), None)
    if series and loading_start is not None:
        phases.insert(0, {
            "key": "setup",
            "label": "准备",
            "start_frame": series[0]["frame_index"],
            "end_frame": max(series[0]["frame_index"], loading_start - 1),
        })
    landing = action.get("landing_observation") or {}
    if landing.get("status") == "AVAILABLE":
        phases.append({
            "key": "landing_recovery",
            "label": "落地恢复",
            "start_frame": landing["landing_frame"],
            "end_frame": landing["stable_window_end_frame"],
        })
    phases.sort(key=lambda item: (item["start_frame"], item["end_frame"]))

    scale_values = [
        float(item["body_height_px"])
        for item in series
        if item.get("body_height_px") and float(item["body_height_px"]) > 1
    ]
    scale = statistics.median(scale_values) if scale_values else None
    deepest = action.get("deepest_knee_bend") or {}
    deepest_frame = deepest.get("frame_index")
    release_frame = action.get("release_frame")
    setup_end = next((item["end_frame"] for item in phases if item["key"] == "setup"), None)
    setup_rows = [
        item for item in series
        if setup_end is not None and item["frame_index"] <= setup_end
    ]
    drive_rows = [
        item for item in series
        if deepest_frame is not None and release_frame is not None
        and deepest_frame <= item["frame_index"] <= release_frame
    ]

    stance = {"status": "WITHHELD", "reason": "准备阶段内可用双脚画面少于 3 帧。"}
    stance_values = [
        float(item["stance_width_px"]) / scale
        for item in setup_rows
        if scale and item.get("stance_width_px") is not None
    ]
    if len(stance_values) >= 3:
        stance = {
            "status": "OBSERVED_2D",
            "median_body_heights": round(statistics.median(stance_values), 3),
            "sample_count": len(stance_values),
            "view_dependent": True,
        }

    hip_values = [float(item["hip_angle_deg"]) for item in drive_rows if item.get("hip_angle_deg") is not None]
    hip_range = ({
        "status": "OBSERVED_2D",
        "range_deg": round(max(hip_values) - min(hip_values), 1),
        "sample_count": len(hip_values),
        "view_dependent": True,
    } if len(hip_values) >= 4 else {
        "status": "WITHHELD",
        "reason": "向上阶段内可用髋、膝和肩部画面少于 4 帧。",
    })

    pelvis_rows = [item for item in series if item.get("pelvis_y_px") is not None]
    deepest_row = next((item for item in pelvis_rows if item["frame_index"] == deepest_frame), None)
    apex = action.get("pelvis_apex") or {}
    apex_row = next((item for item in pelvis_rows if item["frame_index"] == apex.get("frame_index")), None)
    pelvis_vertical = {"status": "WITHHELD", "reason": "没有连续看清下沉、最低点和身体最高点。"}
    loading_pelvis = [
        item for item in pelvis_rows
        if setup_end is not None and deepest_frame is not None
        and setup_end <= item["frame_index"] <= deepest_frame
    ]
    if scale and len(loading_pelvis) >= 3 and deepest_row and apex_row:
        pelvis_vertical = {
            "status": "OBSERVED_2D_PROXY",
            "loading_vertical_range_body_heights": round(
                (max(item["pelvis_y_px"] for item in loading_pelvis)
                 - min(item["pelvis_y_px"] for item in loading_pelvis)) / scale,
                3,
            ),
            "drive_rise_body_heights": round((deepest_row["pelvis_y_px"] - apex_row["pelvis_y_px"]) / scale, 3),
            "view_dependent": True,
        }

    ball_rows = [
        item for item in drive_rows
        if item.get("ball_y_px") is not None and item.get("pelvis_y_px") is not None
    ]
    ball_rise_frame = None
    if scale and len(ball_rows) >= 4:
        for first, later in zip(ball_rows, ball_rows[3:]):
            relative_rise = (
                (first["ball_y_px"] - first["pelvis_y_px"])
                - (later["ball_y_px"] - later["pelvis_y_px"])
            ) / scale
            if relative_rise >= 0.05:
                ball_rise_frame = first["frame_index"]
                break

    event_rows = [
        ("loading_onset", next((item["start_frame"] for item in phases if item["key"] == "loading"), None), "OBSERVED_2D"),
        ("deepest_loading", deepest_frame, "OBSERVED_2D"),
        ("knee_extension_peak", (action.get("peak_knee_extension") or {}).get("frame_index"), "ESTIMATED_2D"),
        ("hip_extension_peak", (action.get("peak_hip_extension") or {}).get("frame_index"), "ESTIMATED_2D"),
        ("ball_rise_start", ball_rise_frame, "ESTIMATED_DIRECT_BALL"),
        ("elbow_extension_peak", (action.get("peak_elbow_extension") or {}).get("frame_index"), "ESTIMATED_2D"),
        ("release", release_frame, "MODEL_CONFIRMED_EVENT"),
        ("pelvis_apex", apex.get("frame_index"), "OBSERVED_2D_PROXY"),
        ("landing", landing.get("landing_frame") if landing.get("status") == "AVAILABLE" else None, "OBSERVED_2D_PROXY"),
    ]
    timeline = [
        {
            "key": key,
            "frame_index": frame,
            "relative_to_release_ms": round((frame - release_frame) * 1000 / fps),
            "status": status,
        }
        for key, frame, status in event_rows
        if frame is not None and release_frame is not None
    ]
    timeline.sort(key=lambda item: (item["frame_index"], item["key"]))
    event_map = {item["key"]: item["frame_index"] for item in timeline}

    def frame_gap(first: str, second: str) -> int | None:
        if first not in event_map or second not in event_map:
            return None
        return round((event_map[second] - event_map[first]) * 1000 / fps)

    return {
        "version": COORDINATION_ANALYSIS_VERSION,
        "status": "AVAILABLE",
        "scope": "phase_aligned_whole_body_2d_coordination",
        "phases": phases,
        "timeline": timeline,
        "metrics": {
            "stance_width": stance,
            "hip_activity_range": hip_range,
            "pelvis_vertical_motion": pelvis_vertical,
            "knee_to_hip_peak_ms": frame_gap("knee_extension_peak", "hip_extension_peak"),
            "hip_to_elbow_peak_ms": frame_gap("hip_extension_peak", "elbow_extension_peak"),
            "knee_to_elbow_peak_ms": frame_gap("knee_extension_peak", "elbow_extension_peak"),
            "ball_rise_to_release_ms": frame_gap("ball_rise_start", "release"),
        },
        "continuity": {
            "pre_release_pause": action.get("pre_release_motion_pause"),
            "ball_body_delay": action.get("late_ball_lift_sequence"),
            "ball_loading_reversal": action.get("ball_loading_sequence"),
            "hand_loading_order": action.get("early_hand_set_sequence"),
            "follow_through": action.get("follow_through_arm_evidence"),
            "landing": action.get("landing_observation"),
        },
        "qualification": {
            "pose_frame_count": len(series),
            "direct_ball_drive_frame_count": len(ball_rows),
            "subject_height_frame_fraction": action.get("subject_height_frame_fraction"),
            "shooting_side": {
                "value": action.get("shooting_side"),
                **(action.get("shooting_side_reliability") or {"status": "UNCERTAIN"}),
            },
            "side_specific_metrics": "REQUIRES_RELIABLE_VIEW_AND_HANDEDNESS",
            "three_dimensional_claims": "WITHHELD_MONOCULAR_2D_ONLY",
        },
        "interpretation_limit": "二维单目阶段与时序事实；不输出真实三维角度、关节力矩、地面反作用力或因果结论。",
    }


def withhold_clear_non_shot(
    action: dict[str, Any], advanced_eye: dict[str, Any]
) -> dict[str, Any]:
    """Suppress an arbitrary pose peak when ball and body both show no shot."""
    qualification = advanced_eye.get("qualification") or {}
    if action.get("status") != "AVAILABLE":
        return action
    follow = action.get("follow_through_arm_evidence") or {}
    motion = action.get("loading_to_release_motion") or {}
    wrist_above = float(follow.get("wrist_above_shoulder_fraction") or 0.0)
    knee_extension = abs(float(motion.get("knee_extension_deg") or 0.0))
    elbow_extension = abs(float(motion.get("elbow_extension_deg") or 0.0))
    release_height = action.get("release_height_body_heights")
    low_release = release_height is None or float(release_height) < 0.90
    hand_ball_distance = action.get("hand_ball_distance_body_heights_at_release")
    release_frame = advanced_eye.get("strict_release_frame")
    direct_track = {
        int(item["frame_index"]): item
        for item in advanced_eye.get("track") or []
        if str(item.get("observation_type") or "").startswith("OBSERVED")
    }
    initial_downward_diameters = None
    if release_frame is not None:
        start = next(
            (direct_track.get(frame) for frame in range(int(release_frame), int(release_frame) + 2)
             if direct_track.get(frame)),
            None,
        )
        early_points = [
            direct_track[frame]
            for frame in range(int(release_frame) + 1, int(release_frame) + 5)
            if frame in direct_track
        ]
        end = max(early_points, key=lambda item: float(item["center_y_px"]), default=None)
        if start and end:
            scale = max(
                (float(start.get("apparent_short_side_px") or 0)
                 + float(end.get("apparent_short_side_px") or 0)) / 2,
                1.0,
            )
            initial_downward_diameters = (
                float(end["center_y_px"]) - float(start["center_y_px"])
            ) / scale
    static_or_background = (
        qualification.get("reason")
        == "static_or_background_track_has_no_sufficient_direct_ball_evidence"
    )
    downward_dribble = (
        initial_downward_diameters is not None
        and initial_downward_diameters >= 0.50
        and low_release
    )
    static_false_target = static_or_background and (
        (low_release and knee_extension <= 10.0 and elbow_extension <= 10.0)
        or (
            hand_ball_distance is not None
            and float(hand_ball_distance) >= 0.35
        )
    )
    if not (
        wrist_above <= 0.20
        and (downward_dribble or static_false_target)
    ):
        return action
    return {
        "status": "WITHHELD_NO_SHOT",
        "scope": "pose_and_ball_shot_intent_gate",
        "reason": "画面中有持球或运球动作，但没有形成可确认的投篮出手与随挥。",
        "evidence": {
            "ball_qualification_reason": qualification.get("reason"),
            "wrist_above_shoulder_fraction": wrist_above,
            "knee_extension_deg": knee_extension,
            "elbow_extension_deg": elbow_extension,
            "release_height_body_heights": release_height,
            "hand_ball_distance_body_heights_at_release": hand_ball_distance,
            "initial_downward_motion_diameters": (
                round(initial_downward_diameters, 3)
                if initial_downward_diameters is not None else None
            ),
        },
    }


def gate_trajectory_for_no_shot(
    quality: dict[str, Any], action: dict[str, Any]
) -> dict[str, Any]:
    """Do not expose a candidate flight after the action layer rejects a shot."""
    if action.get("status") != "WITHHELD_NO_SHOT":
        return quality
    return {
        **quality,
        "flight_trajectory_ready": False,
        "reason": "系统没有确认这是一次完整投篮，因此不把零散的篮球位置连成球路。",
    }


def recover_later_shot_event(
    action: dict[str, Any],
    advanced_eye: dict[str, Any],
    pose_release_frame: int | None,
    release_ball_evidence: dict[str, Any],
    fps: float,
    frame_height_px: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retry a later pose event after an early dribble event is rejected."""
    if action.get("status") != "WITHHELD_NO_SHOT" or pose_release_frame is None:
        return advanced_eye, action
    old_release = advanced_eye.get("strict_release_frame")
    later_release = int(pose_release_frame)
    if old_release is None or later_release - int(old_release) < 12:
        return advanced_eye, action
    direct = [
        item for item in release_ball_evidence.get("frames") or []
        if item.get("has_detection")
    ]
    best_confidence = max((float(item.get("confidence") or 0) for item in direct), default=0.0)
    if len(direct) < 3 or best_confidence < 0.50:
        return advanced_eye, action

    candidate_eye = copy.deepcopy(advanced_eye)
    track = sorted(candidate_eye.get("track") or [], key=lambda item: int(item["frame_index"]))
    post_release = [
        item for item in track
        if int(item["frame_index"]) > later_release
        and str(item.get("observation_type") or "").startswith("OBSERVED")
    ]
    teleport_frame = None
    for previous, current in zip(post_release, post_release[1:]):
        scale = max(
            float(previous.get("apparent_short_side_px") or 0),
            float(current.get("apparent_short_side_px") or 0),
            1.0,
        )
        displacement = math.hypot(
            float(current["center_x_px"]) - float(previous["center_x_px"]),
            float(current["center_y_px"]) - float(previous["center_y_px"]),
        )
        if displacement > 6.0 * scale:
            teleport_frame = int(current["frame_index"])
            candidate_eye["track"] = [
                item for item in track if int(item["frame_index"]) < teleport_frame
            ]
            break

    flight = select_trusted_flight_candidate(
        {"track": candidate_eye.get("track") or []}, later_release
    )
    flight_available = flight.get("status") == "AVAILABLE"
    first_post_frame = next(
        (
            int(item["frame_index"])
            for item in candidate_eye.get("track") or []
            if int(item["frame_index"]) > later_release
        ),
        later_release,
    )
    candidate_eye.update(
        status=(
            "V3_LATER_SHOT_EVENT_RECOVERY"
            if flight_available else "V3_LATER_ACTION_EVENT_RECOVERY"
        ),
        strict_release_frame=later_release,
        release_epoch_frames=[later_release, first_post_frame],
        trusted_flight_frames=(
            [int(flight["start_frame"]), int(flight["end_frame"])]
            if flight_available else [None, None]
        ),
        qualification=(
            flight.get("identity_evidence")
            if flight_available else {
                "status": "WITHHELD",
                "reason": "later_shot_observed_but_continuous_free_flight_too_short",
            }
        ),
        later_event_recovery={
            "rejected_release_frame": int(old_release),
            "recovered_release_frame": later_release,
            "direct_detector_frames": len(direct),
            "best_detector_confidence": round(best_confidence, 4),
            "identity_teleport_frame": teleport_frame,
            "trusted_flight_status": flight.get("status"),
        },
    )
    candidate_action = withhold_clear_non_shot(
        analyze_action_sequence(candidate_eye, fps, frame_height_px), candidate_eye
    )
    if candidate_action.get("status") != "AVAILABLE":
        return advanced_eye, action
    candidate_action["release_recovery"] = candidate_eye["later_event_recovery"]
    return candidate_eye, candidate_action


def detect_frame(frame) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []

    if MODEL_PATH.exists():
        custom_results = get_custom_model().predict(
            frame,
            imgsz=640,
            conf=0.12,
            verbose=False,
            device=INFERENCE_DEVICE,
        )
        if custom_results and custom_results[0].boxes is not None:
            for box in custom_results[0].boxes:
                class_id = int(box.cls[0].item())
                class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": float(box.conf[0].item()),
                        "xyxy": xyxy,
                        "source": "custom",
                    }
                )

    coco_results = get_coco_model().predict(
        frame,
        imgsz=640,
        conf=0.10,
        classes=[0, 32],
        verbose=False,
        device=INFERENCE_DEVICE,
    )
    if coco_results and coco_results[0].boxes is not None:
        for box in coco_results[0].boxes:
            coco_class_id = int(box.cls[0].item())
            coco_name = get_coco_model().names[coco_class_id]
            if coco_name == "person":
                class_id = 2
                class_name = "player"
            elif coco_name == "sports ball":
                class_id = 0
                class_name = "ball"
            else:
                continue
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": float(box.conf[0].item()),
                    "xyxy": xyxy,
                    "source": "coco",
                }
            )
    return detections


def release_ball_detections(frame, model: YOLO) -> list[dict[str, Any]]:
    results = model.predict(
        frame,
        imgsz=640,
        conf=RELEASE_BALL_CONFIDENCE,
        verbose=False,
        device=INFERENCE_DEVICE,
    )
    detections: list[dict[str, Any]] = []
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            class_id = int(box.cls[0].item())
            if class_id != 0:
                continue
            detections.append(
                {
                    "bbox": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                    "confidence": round(float(box.conf[0].item()), 4),
                    "source": "release_ball_yolo",
                }
            )
    return detections


def _observation_status(candidate_count: int) -> str:
    if candidate_count == 1:
        return "DETECTED"
    if candidate_count > 1:
        return "MULTIPLE"
    return "MISSING"


def _general_ball_candidate(item: dict[str, Any]) -> BallObservationCandidate:
    bbox = [round(float(value), 2) for value in item["xyxy"]]
    return BallObservationCandidate(
        bbox=bbox,
        center_x_px=(bbox[0] + bbox[2]) / 2,
        center_y_px=(bbox[1] + bbox[3]) / 2,
        confidence=round(float(item["confidence"]), 4),
        source=item.get("source") or "general_ball",
    )


def _release_ball_candidate(item: dict[str, Any]) -> BallObservationCandidate:
    bbox = item["bbox"]
    return BallObservationCandidate(
        bbox=bbox,
        center_x_px=(bbox[0] + bbox[2]) / 2,
        center_y_px=(bbox[1] + bbox[3]) / 2,
        confidence=item["confidence"],
        source=item["source"],
    )


def _candidate_overlap(
    first: BallObservationCandidate, second: BallObservationCandidate
) -> bool:
    distance = math.hypot(
        first.center_x_px - second.center_x_px,
        first.center_y_px - second.center_y_px,
    )
    first_size = math.hypot(
        first.bbox[2] - first.bbox[0], first.bbox[3] - first.bbox[1]
    )
    second_size = math.hypot(
        second.bbox[2] - second.bbox[0], second.bbox[3] - second.bbox[1]
    )
    return distance <= max(12.0, 0.6 * max(first_size, second_size))


def _fused_frame_candidates(
    frame: DenseBallFrameObservation,
) -> list[BallObservationCandidate]:
    fused = list(frame.release_ball_candidates)
    for general in frame.general_ball_candidates:
        overlap_index = next(
            (
                index
                for index, release in enumerate(fused)
                if _candidate_overlap(release, general)
            ),
            None,
        )
        if overlap_index is None:
            fused.append(general)
            continue
        release = fused[overlap_index]
        fused[overlap_index] = BallObservationCandidate(
            bbox=release.bbox,
            center_x_px=release.center_x_px,
            center_y_px=release.center_y_px,
            confidence=max(release.confidence, general.confidence),
            source=f"{release.source}+coco",
        )
    return fused


def _candidate_evidence_score(candidate: BallObservationCandidate) -> float:
    source = candidate.source
    return (
        float(candidate.confidence)
        + (0.35 if "release_ball_yolo" in source else 0.0)
        + (0.18 if "+coco" in source else 0.0)
    )


def recover_release_from_local_flight(
    evidence: DenseBallObservationEvidence,
    pose_release_frame: int | None,
) -> tuple[DenseBallObservationEvidence, dict[str, Any] | None]:
    """Recover a missed release from a short, hand-linked free-flight segment."""
    if pose_release_frame is None or evidence.scan_stride != 1:
        return evidence, None

    def wrists(frame: DenseBallFrameObservation) -> list[tuple[float, float]]:
        if not frame.pose:
            return []
        points = {item.get("name"): item for item in frame.pose.get("keypoints", [])}
        return [
            (float(item["x"]), float(item["y"]))
            for name in ("left_wrist", "right_wrist")
            if (item := points.get(name)) and float(item.get("confidence") or 0) >= 0.25
        ]

    rows: list[tuple[int, DenseBallFrameObservation, BallObservationCandidate, float]] = []
    for position, frame in enumerate(evidence.frames):
        candidates = _fused_frame_candidates(frame)
        hand_points = wrists(frame)
        if not candidates or not hand_points or frame.frame_index > pose_release_frame + 18:
            continue
        ranked = sorted([
            (
                min(math.hypot(ball.center_x_px - x, ball.center_y_px - y)
                    for x, y in hand_points),
                ball,
            )
            for ball in candidates
        ], key=lambda item: item[0])
        hand_distance, ball = ranked[0]
        ball_size = math.hypot(ball.bbox[2] - ball.bbox[0], ball.bbox[3] - ball.bbox[1])
        if len(ranked) > 1:
            if hand_distance > 3 * ball_size or ranked[1][0] < 2.5 * max(hand_distance, ball_size):
                continue
        elif hand_distance > 3 * ball_size and 0 < position < len(evidence.frames) - 1:
            neighbors = (evidence.frames[position - 1], evidence.frames[position + 1])
            if all(any(math.hypot(
                candidate.center_x_px - ball.center_x_px,
                candidate.center_y_px - ball.center_y_px,
            ) < 2 for candidate in _fused_frame_candidates(neighbor)) for neighbor in neighbors):
                continue
        rows.append((position, frame, ball, hand_distance))

    for offset in range(len(rows) - 2):
        run = rows[offset:offset + 3]
        gaps = [
            run[index + 1][1].frame_index - run[index][1].frame_index
            for index in range(2)
        ]
        if any(gap not in {1, 2} for gap in gaps):
            continue
        sizes = [math.hypot(
            row[2].bbox[2] - row[2].bbox[0],
            row[2].bbox[3] - row[2].bbox[1],
        ) for row in run]
        if min(sizes) <= 0 or max(sizes) > min(sizes) * 1.5:
            continue
        distances = [row[3] / size for row, size in zip(run, sizes)]
        velocities = [
            (
                (run[index + 1][2].center_x_px - run[index][2].center_x_px) / gaps[index],
                (run[index + 1][2].center_y_px - run[index][2].center_y_px) / gaps[index],
            )
            for index in range(2)
        ]
        speeds = [math.hypot(*velocity) for velocity in velocities]
        direction_agreement = (
            sum(a * b for a, b in zip(*velocities)) / (speeds[0] * speeds[1])
            if min(speeds) else -1
        )
        if (
            distances[0] > 0.75
            or not (distances[0] < distances[1] < distances[2])
            or distances[2] < 1.2
            or distances[2] - distances[0] < 0.8
            or min(speeds) < 3
            or max(speeds) > min(speeds) * 2.5
            or direction_agreement < 0.75
        ):
            continue
        release_frame = next(
            row[1].frame_index for row, distance in zip(run, distances)
            if distance >= 1.0
        )
        if abs(release_frame - pose_release_frame) > 18:
            continue
        updated = list(evidence.frames)
        for position, frame, candidate, _ in run:
            updated[position] = replace(
                frame,
                selected_ball_observation=candidate,
                confidence=candidate.confidence,
                bbox=candidate.bbox,
                center_x_px=candidate.center_x_px,
                center_y_px=candidate.center_y_px,
                track_membership=True,
            )
        selected_count = sum(frame.selected_ball_observation is not None for frame in updated)
        return replace(
            evidence,
            frames=updated,
            unique_selected_observation_count=selected_count,
            missing_frame_count=max(0, evidence.scanned_frame_count - selected_count),
        ), {
            "release_frame": release_frame,
            "flight_start_frame": run[-1][1].frame_index,
            "flight_end_frame": run[-1][1].frame_index,
            "source": "dense_hand_linked_direct_separation",
            "evidence_scope": "strict_release_event",
        }

    for offset in range(len(rows) - 2):
        run = rows[offset:offset + 3]
        if any(
            run[index + 1][1].frame_index != run[index][1].frame_index + 1
            for index in range(2)
        ):
            continue
        vectors = [
            (
                run[index + 1][2].center_x_px - run[index][2].center_x_px,
                run[index + 1][2].center_y_px - run[index][2].center_y_px,
            )
            for index in range(2)
        ]
        speeds = [math.hypot(*vector) for vector in vectors]
        if min(speeds) < 3 or max(speeds) > min(speeds) * 2.5:
            continue
        direction_agreement = sum(a * b for a, b in zip(*vectors)) / (speeds[0] * speeds[1])
        ball = run[0][2]
        ball_size = math.hypot(ball.bbox[2] - ball.bbox[0], ball.bbox[3] - ball.bbox[1])
        distances = [row[3] for row in run]
        specialist_support = sum("release_ball_yolo" in row[2].source for row in run)
        if (
            direction_agreement < 0.8
            or not (distances[0] < distances[1] < distances[2])
            or distances[2] - distances[0] < max(12.0, ball_size)
            or distances[0] < ball_size * (1.0 if specialist_support >= 2 else 2.5)
        ):
            continue

        velocity_x = sum(vector[0] for vector in vectors) / 2
        velocity_y = sum(vector[1] for vector in vectors) / 2
        first_position, first_frame = run[0][0], run[0][1]
        contact_frame = None
        for position in range(first_position - 1, max(-1, first_position - 13), -1):
            frame = evidence.frames[position]
            hand_points = wrists(frame)
            if not hand_points:
                continue
            frames_back = first_frame.frame_index - frame.frame_index
            predicted_x = ball.center_x_px - velocity_x * frames_back
            predicted_y = ball.center_y_px - velocity_y * frames_back
            if min(
                math.hypot(predicted_x - x, predicted_y - y) for x, y in hand_points
            ) <= max(16.0, ball_size * 1.5):
                contact_frame = frame.frame_index
                break
        if contact_frame is None:
            continue
        if abs(contact_frame + 1 - pose_release_frame) > 18:
            continue

        updated = list(evidence.frames)
        for position, frame, candidate, _ in run:
            updated[position] = replace(
                frame,
                selected_ball_observation=candidate,
                confidence=candidate.confidence,
                bbox=candidate.bbox,
                center_x_px=candidate.center_x_px,
                center_y_px=candidate.center_y_px,
                track_membership=True,
            )
        selected_count = sum(frame.selected_ball_observation is not None for frame in updated)
        return replace(
            evidence,
            frames=updated,
            unique_selected_observation_count=selected_count,
            missing_frame_count=max(0, evidence.scanned_frame_count - selected_count),
        ), {
            "release_frame": contact_frame + 1,
            "flight_start_frame": first_frame.frame_index,
            "flight_end_frame": run[-1][1].frame_index,
            "source": "dense_hand_linked_local_flight",
            "evidence_scope": "strict_release_event",
        }
    return evidence, None


def augment_release_window_high_resolution(
    video_path: Path,
    evidence: DenseBallObservationEvidence,
    pose_release_frame: int,
    model: YOLO,
) -> DenseBallObservationEvidence:
    """Retry only the release window at 1280 when the normal pass cannot prove flight."""
    if evidence.scan_stride != 1 or not evidence.frames:
        return evidence
    positions = {
        frame.frame_index: position
        for position, frame in enumerate(evidence.frames)
        if abs(frame.frame_index - pose_release_frame) <= 18
    }
    if not positions:
        return evidence
    updated = list(evidence.frames)
    images: list[Any] = []
    frame_positions: list[int] = []

    def detect_batch() -> None:
        if not images:
            return
        results = model.predict(
            images, imgsz=1280, conf=0.05,
            verbose=False, device=INFERENCE_DEVICE,
        )
        for position, result in zip(frame_positions, results):
            candidates = []
            for box in result.boxes:
                if int(box.cls[0]) != 0:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                candidates.append(BallObservationCandidate(
                    bbox=[x1, y1, x2, y2],
                    center_x_px=(x1 + x2) / 2,
                    center_y_px=(y1 + y2) / 2,
                    confidence=float(box.conf[0]),
                    source="release_ball_yolo_hi_res",
                ))
            if candidates:
                updated[position] = replace(
                    updated[position],
                    release_ball_candidates=candidates,
                    release_ball_status=_observation_status(len(candidates)),
                )
        images.clear()
        frame_positions.clear()

    capture = cv2.VideoCapture(str(video_path))
    try:
        first, last = min(positions), max(positions)
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for frame_index in range(first, last + 1):
            ok, image = capture.read()
            if not ok:
                break
            if frame_index not in positions:
                continue
            images.append(image)
            frame_positions.append(positions[frame_index])
            if len(images) == 16:
                detect_batch()
        detect_batch()
    finally:
        capture.release()
    return replace(
        evidence,
        frames=updated,
        release_ball_detected_frame_count=sum(bool(frame.release_ball_candidates) for frame in updated),
        release_multiple_frame_count=sum(len(frame.release_ball_candidates) > 1 for frame in updated),
    )


def select_dense_ball_track(
    frames: list[DenseBallFrameObservation],
    release_frame: int | None,
    image_width: int,
    image_height: int,
) -> list[DenseBallFrameObservation]:
    """Select direct observations using detector agreement and local continuity."""
    if not frames:
        return frames
    pools = [_fused_frame_candidates(frame) for frame in frames]
    anchored = [
        (index, candidate)
        for index, candidates in enumerate(pools)
        for candidate in candidates
        if "release_ball_yolo" in candidate.source
    ]
    general_only = not anchored
    if general_only:
        anchored = [
            (index, candidate)
            for index, candidates in enumerate(pools)
            for candidate in candidates
            if candidate.source == "coco"
        ]
        if not anchored:
            return frames
    target = release_frame if release_frame is not None else frames[len(frames) // 2].frame_index
    diagonal = max(math.hypot(image_width, image_height), 1.0)

    def grow(seed_index: int, seed: BallObservationCandidate) -> dict[int, BallObservationCandidate]:
        track = {seed_index: seed}

        def extend(indices: range) -> None:
            previous_index = seed_index
            previous_candidate = seed
            older_index: int | None = None
            older_candidate: BallObservationCandidate | None = None
            for index in indices:
                candidates = pools[index]
                if not candidates:
                    continue
                frame_gap = abs(frames[index].frame_index - frames[previous_index].frame_index)
                if frame_gap > 8:
                    continue  # A distant detection cannot re-establish ball identity by confidence alone.
                predicted_x = previous_candidate.center_x_px
                predicted_y = previous_candidate.center_y_px
                if older_candidate is not None and older_index is not None:
                    prior_gap = abs(frames[previous_index].frame_index - frames[older_index].frame_index)
                    if prior_gap:
                        scale = frame_gap / prior_gap
                        predicted_x += (previous_candidate.center_x_px - older_candidate.center_x_px) * scale
                        predicted_y += (previous_candidate.center_y_px - older_candidate.center_y_px) * scale
                limit = max(12.0, diagonal * min(0.18, 0.04 * math.sqrt(frame_gap)))
                reachable = [
                    item
                    for item in candidates
                    if math.hypot(item.center_x_px - predicted_x, item.center_y_px - predicted_y) <= limit
                ]
                if not reachable:
                    continue
                choice = max(
                    reachable,
                    key=lambda item: _candidate_evidence_score(item)
                    - math.hypot(item.center_x_px - predicted_x, item.center_y_px - predicted_y) / limit,
                )
                track[index] = choice
                older_index, older_candidate = previous_index, previous_candidate
                previous_index, previous_candidate = index, choice

        extend(range(seed_index + 1, len(frames)))
        extend(range(seed_index - 1, -1, -1))
        return track

    if general_only:
        release_time = next(
            (frame.timestamp for frame in frames if frame.frame_index == release_frame), None
        )

        def near_release(track: dict[int, BallObservationCandidate]) -> bool:
            if release_frame is None:
                return True
            if release_time is not None:
                return any(
                    frames[index].timestamp is not None
                    and abs(frames[index].timestamp - release_time) <= 0.75
                    for index in track
                )
            return min(abs(frames[index].frame_index - release_frame) for index in track) <= 20

        seeds = sorted(
            anchored,
            key=lambda item: (
                abs(frames[item[0]].frame_index - target),
                -_candidate_evidence_score(item[1]),
            ),
        )[:32]
        tracks = [grow(index, seed) for index, seed in seeds]
        tracks = [
            track for track in tracks
            if len(track) >= 3
            and near_release(track)
            and math.hypot(
                track[min(track)].center_x_px - track[max(track)].center_x_px,
                track[min(track)].center_y_px - track[max(track)].center_y_px,
            ) >= max(
                12.0,
                track[min(track)].bbox[2] - track[min(track)].bbox[0],
                track[min(track)].bbox[3] - track[min(track)].bbox[1],
            )
        ]
        if not tracks:
            return frames
        selected = max(
            tracks,
            key=lambda track: (
                len(track), -min(abs(frames[index].frame_index - target) for index in track)
            ),
        )
    else:
        seed_index, seed = max(
            anchored,
            key=lambda item: (
                -abs(frames[item[0]].frame_index - target),
                _candidate_evidence_score(item[1]),
            ),
        )
        selected = grow(seed_index, seed)
    if not general_only and len(selected) < 3:
        general_frames = [
            replace(
                frame, release_ball_candidates=[], selected_ball_observation=None,
                confidence=None, bbox=None, center_x_px=None, center_y_px=None,
                track_membership=False,
            )
            for frame in frames
        ]
        general_track = select_dense_ball_track(
            general_frames, release_frame, image_width, image_height,
        )
        if sum(frame.selected_ball_observation is not None for frame in general_track) >= 3:
            selected = {
                index: frame.selected_ball_observation
                for index, frame in enumerate(general_track)
                if frame.selected_ball_observation is not None
            }
    # A short held-ball prefix can hide a longer flight track near release.
    if not general_only and len(selected) < 4:
        target_frame = min(frames, key=lambda frame: abs(frame.frame_index - target))
        nearby_seeds = sorted(
            (
                (index, candidate) for index, candidate in anchored
                if (
                    target_frame.timestamp is not None
                    and frames[index].timestamp is not None
                    and abs(frames[index].timestamp - target_frame.timestamp) <= 0.75
                ) or (
                    target_frame.timestamp is None
                    and abs(frames[index].frame_index - target) <= 20
                )
            ),
            key=lambda item: abs(frames[item[0]].frame_index - target),
        )[:32]
        alternatives = [grow(index, candidate) for index, candidate in nearby_seeds]
        alternatives = [
            track for track in alternatives
            if len(track) >= 3
            and math.hypot(
                track[min(track)].center_x_px - track[max(track)].center_x_px,
                track[min(track)].center_y_px - track[max(track)].center_y_px,
            ) >= max(
                12.0,
                track[min(track)].bbox[2] - track[min(track)].bbox[0],
                track[min(track)].bbox[3] - track[min(track)].bbox[1],
            )
        ]
        if alternatives:
            longer = max(alternatives, key=len)
            if len(longer) > len(selected):
                selected = longer
    return [
        replace(
            frame,
            selected_ball_observation=selected.get(index),
            confidence=selected[index].confidence if index in selected else None,
            bbox=selected[index].bbox if index in selected else None,
            center_x_px=selected[index].center_x_px if index in selected else None,
            center_y_px=selected[index].center_y_px if index in selected else None,
            track_membership=index in selected,
        )
        for index, frame in enumerate(frames)
    ]


def confirm_general_track_at_high_resolution(
    video_path: Path,
    frames: list[DenseBallFrameObservation],
    model: YOLO,
) -> tuple[list[DenseBallFrameObservation], int]:
    """Use the specialist at 1280 only around an existing general-detector track."""
    selected = [
        (index, frame.selected_ball_observation)
        for index, frame in enumerate(frames)
        if frame.selected_ball_observation and frame.selected_ball_observation.source == "coco"
    ]
    if not selected:
        return frames, 0
    indices = {frames[index].frame_index: index for index, _ in selected}
    images = []
    frame_positions = []
    updated = list(frames)
    confirmed = 0

    def confirm_batch() -> None:
        nonlocal confirmed
        if not images:
            return
        results = model.predict(
            images, imgsz=1280, conf=0.05,
            verbose=False, device=INFERENCE_DEVICE,
        )
        for position, result in zip(frame_positions, results):
            reference = frames[position].selected_ball_observation
            if reference is None:
                continue
            size = max(reference.bbox[2] - reference.bbox[0], reference.bbox[3] - reference.bbox[1])
            nearby = []
            for box in result.boxes:
                if int(box.cls[0]) != 0:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if math.hypot(cx - reference.center_x_px, cy - reference.center_y_px) <= max(12, size):
                    nearby.append(BallObservationCandidate(
                        bbox=[x1, y1, x2, y2], center_x_px=cx, center_y_px=cy,
                        confidence=float(box.conf[0]), source="release_ball_yolo_hi_res",
                    ))
            if nearby:
                best = max(nearby, key=lambda candidate: candidate.confidence)
                fused = BallObservationCandidate(
                    bbox=best.bbox,
                    center_x_px=best.center_x_px,
                    center_y_px=best.center_y_px,
                    confidence=max(best.confidence, reference.confidence),
                    source="release_ball_yolo_hi_res+coco",
                )
                updated[position] = replace(
                    updated[position], release_ball_candidates=[best],
                    release_ball_status="DETECTED",
                    selected_ball_observation=fused, confidence=fused.confidence,
                    bbox=fused.bbox, center_x_px=fused.center_x_px,
                    center_y_px=fused.center_y_px,
                )
                confirmed += 1
        images.clear()
        frame_positions.clear()

    capture = cv2.VideoCapture(str(video_path))
    try:
        first, last = min(indices), max(indices)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            return frames, 0
        for frame_index in range(first, last + 1):
            ok, image = capture.read()
            if not ok:
                break
            if frame_index in indices:
                images.append(image)
                frame_positions.append(indices[frame_index])
                if len(images) == 16:
                    confirm_batch()
        confirm_batch()
    finally:
        capture.release()
    return updated, confirmed


def bridge_ball_display_track(
    video_path: Path,
    frames: list[DenseBallFrameObservation],
    fps: float,
) -> list[DenseBallFrameObservation]:
    """Fill a detector-confirmed gap for display; estimates never enter measurement."""
    if not hasattr(cv2, "TrackerCSRT_create") or not frames:
        return frames
    selected_indices = [index for index, frame in enumerate(frames) if frame.selected_ball_observation]
    if not selected_indices:
        return frames
    anchor_index = selected_indices[0]
    anchor = frames[anchor_index].selected_ball_observation
    if anchor is None:
        return frames
    max_gap = min(90, round(max(fps, 1) * 2))
    candidate_indices = [
        index for index in range(anchor_index - 2, -1, -1)
        if frames[index].release_ball_candidates
        and 2 <= frames[anchor_index].frame_index - frames[index].frame_index <= max_gap
        and frames[index + 1].frame_index == frames[index].frame_index + 1
        and not frames[index + 1].release_ball_candidates
    ][:5]
    if not candidate_indices:
        return frames
    capture = cv2.VideoCapture(str(video_path))
    try:
        for start_index in candidate_indices:
            for candidate in sorted(
                frames[start_index].release_ball_candidates,
                key=_candidate_evidence_score,
                reverse=True,
            )[:2]:
                x1, y1, x2, y2 = candidate.bbox
                if x2 <= x1 or y2 <= y1:
                    continue
                capture.set(cv2.CAP_PROP_POS_FRAMES, frames[start_index].frame_index)
                ok, image = capture.read()
                if not ok:
                    continue
                tracker = cv2.TrackerCSRT_create()
                tracker.init(image, tuple(round(value) for value in (x1, y1, x2 - x1, y2 - y1)))
                estimates = {}
                for index in range(start_index + 1, anchor_index + 1):
                    if frames[index].frame_index != frames[index - 1].frame_index + 1:
                        break
                    ok, image = capture.read()
                    if not ok:
                        break
                    tracked, box = tracker.update(image)
                    if not tracked:
                        break
                    px, py, width, height = box
                    if width <= 0 or height <= 0:
                        break
                    estimates[index] = {
                        "bbox": [px, py, px + width, py + height],
                        "center_x_px": px + width / 2,
                        "center_y_px": py + height / 2,
                        "source": "csrt_confirmed_bridge",
                    }
                endpoint = estimates.get(anchor_index)
                if not endpoint:
                    continue
                ball_size = max(anchor.bbox[2] - anchor.bbox[0], anchor.bbox[3] - anchor.bbox[1])
                error = math.hypot(
                    endpoint["center_x_px"] - anchor.center_x_px,
                    endpoint["center_y_px"] - anchor.center_y_px,
                )
                if error > max(12.0, ball_size * 0.7):
                    continue
                updated = list(frames)
                for index, estimate in estimates.items():
                    if index < anchor_index:
                        updated[index] = replace(updated[index], display_ball_estimate=estimate)
                updated[start_index] = replace(
                    updated[start_index],
                    selected_ball_observation=candidate,
                    confidence=candidate.confidence,
                    bbox=candidate.bbox,
                    center_x_px=candidate.center_x_px,
                    center_y_px=candidate.center_y_px,
                    track_membership=True,
                    display_ball_estimate=None,
                )
                for index in range(start_index - 1, -1, -1):
                    if updated[index + 1].frame_index != updated[index].frame_index + 1:
                        break
                    options = updated[index].release_ball_candidates
                    if len(options) != 1:
                        break
                    direct = options[0]
                    successor = updated[index + 1].selected_ball_observation
                    if successor is None or math.hypot(
                        direct.center_x_px - successor.center_x_px,
                        direct.center_y_px - successor.center_y_px,
                    ) > max(12.0, ball_size):
                        break
                    updated[index] = replace(
                        updated[index],
                        selected_ball_observation=direct,
                        confidence=direct.confidence,
                        bbox=direct.bbox,
                        center_x_px=direct.center_x_px,
                        center_y_px=direct.center_y_px,
                        track_membership=True,
                    )
                return updated
    finally:
        capture.release()
    return frames


def estimate_handheld_ball_prefix(
    video_path: Path,
    evidence: DenseBallObservationEvidence,
    release_frame: int | None,
) -> DenseBallObservationEvidence:
    """Show a pre-release tracker estimate only while it stays near a visible hand."""
    frames = evidence.frames
    if not hasattr(cv2, "TrackerCSRT_create") or evidence.scan_stride != 1 or release_frame is None:
        return evidence
    first_index = next((index for index, frame in enumerate(frames) if frame.selected_ball_observation), None)
    if first_index is None or first_index == 0 or frames[first_index].frame_index > release_frame:
        return evidence
    anchor = frames[first_index].selected_ball_observation
    if anchor is None:
        return evidence
    x1, y1, x2, y2 = anchor.bbox
    ball_size = max(x2 - x1, y2 - y1)
    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frames[first_index].frame_index)
        ok, image = capture.read()
        if not ok:
            return evidence
        tracker = cv2.TrackerCSRT_create()
        tracker.init(image, tuple(round(value) for value in (x1, y1, x2 - x1, y2 - y1)))
        updated = list(frames)
        previous_center = (anchor.center_x_px, anchor.center_y_px)
        for index in range(first_index - 1, -1, -1):
            if frames[index + 1].frame_index != frames[index].frame_index + 1:
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, frames[index].frame_index)
            ok, image = capture.read()
            if not ok:
                break
            tracked, box = tracker.update(image)
            if not tracked:
                break
            px, py, width, height = box
            center = (px + width / 2, py + height / 2)
            wrists = [
                point for point in (frames[index].pose or {}).get("keypoints", [])
                if point.get("name") in {"left_wrist", "right_wrist"}
                and float(point.get("confidence") or 0) >= 0.35
            ]
            if (
                not wrists
                or min(math.hypot(center[0] - point["x"], center[1] - point["y"]) for point in wrists)
                > ball_size * 1.4
                or math.hypot(center[0] - previous_center[0], center[1] - previous_center[1])
                > ball_size * 1.5
                or not 0.5 * ball_size <= max(width, height) <= 1.6 * ball_size
                or center[0] < 0 or center[1] < 0
                or center[0] >= image.shape[1] or center[1] >= image.shape[0]
            ):
                break
            if updated[index].selected_ball_observation is None and updated[index].display_ball_estimate is None:
                updated[index] = replace(
                    updated[index],
                    display_ball_estimate={
                        "bbox": [px, py, px + width, py + height],
                        "center_x_px": center[0],
                        "center_y_px": center[1],
                        "source": "csrt_hand_constrained",
                    },
                )
            previous_center = center
        return replace(evidence, frames=updated)
    finally:
        capture.release()


def _fill_confirmed_ball_gaps_csrt(
    video_path: Path,
    evidence: DenseBallObservationEvidence,
) -> DenseBallObservationEvidence:
    """Track between detector anchors; accept a gap only when the far anchor agrees."""
    frames = evidence.frames
    if not hasattr(cv2, "TrackerCSRT_create") or evidence.scan_stride != 1:
        return evidence
    anchors = [index for index, frame in enumerate(frames) if frame.selected_ball_observation]
    if len(anchors) < 2:
        return evidence
    updated = list(frames)
    capture = cv2.VideoCapture(str(video_path))
    try:
        for start, end in zip(anchors, anchors[1:]):
            if end - start <= 1 or end - start > max(45, round((evidence.fps or 30) * 1.5)):
                continue
            if frames[end].frame_index - frames[start].frame_index != end - start:
                continue
            anchor = frames[start].selected_ball_observation
            target = frames[end].selected_ball_observation
            if anchor is None or target is None:
                continue
            x1, y1, x2, y2 = anchor.bbox
            size = max(x2 - x1, y2 - y1)
            if size < 4:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, frames[start].frame_index)
            ok, image = capture.read()
            if not ok:
                continue
            tracker = cv2.TrackerCSRT_create()
            tracker.init(image, tuple(round(value) for value in (x1, y1, x2 - x1, y2 - y1)))
            estimates = {}
            previous = (anchor.center_x_px, anchor.center_y_px)
            for index in range(start + 1, end + 1):
                ok, image = capture.read()
                if not ok:
                    break
                tracked, box = tracker.update(image)
                if not tracked:
                    break
                px, py, width, height = box
                center = (px + width / 2, py + height / 2)
                if (
                    not 0.55 * size <= max(width, height) <= 1.65 * size
                    or math.hypot(center[0] - previous[0], center[1] - previous[1]) > max(18, size * 1.5)
                    or not 0 <= center[0] < image.shape[1]
                    or not 0 <= center[1] < image.shape[0]
                ):
                    break
                estimates[index] = {
                    "bbox": [px, py, px + width, py + height],
                    "center_x_px": center[0], "center_y_px": center[1],
                    "source": "csrt_confirmed_bridge",
                }
                previous = center
            endpoint = estimates.get(end)
            if endpoint is None or math.hypot(
                endpoint["center_x_px"] - target.center_x_px,
                endpoint["center_y_px"] - target.center_y_px,
            ) > max(12, size * 0.7):
                continue
            for index in range(start + 1, end):
                if not updated[index].selected_ball_observation and not updated[index].display_ball_estimate:
                    updated[index] = replace(updated[index], display_ball_estimate=estimates[index])
    finally:
        capture.release()
    return replace(evidence, frames=updated)


def fill_confirmed_ball_gaps(
    video_path: Path,
    evidence: DenseBallObservationEvidence,
) -> DenseBallObservationEvidence:
    """Fill short gaps for display using flow checked against the next detection."""
    evidence = _fill_confirmed_ball_gaps_csrt(video_path, evidence)
    frames = evidence.frames
    if evidence.scan_stride != 1:
        return evidence
    anchors = [index for index, frame in enumerate(frames) if frame.selected_ball_observation]
    updated = list(frames)
    capture = cv2.VideoCapture(str(video_path))
    try:
        for start, end in zip(anchors, anchors[1:]):
            if end - start <= 1 or end - start > 8 or any(
                frames[index].frame_index != frames[start].frame_index + index - start
                for index in range(start + 1, end + 1)
            ):
                continue
            if all(updated[index].selected_ball_observation or updated[index].display_ball_estimate for index in range(start + 1, end)):
                continue
            first = frames[start].selected_ball_observation
            last = frames[end].selected_ball_observation
            if first is None or last is None:
                continue
            size = max(first.bbox[2] - first.bbox[0], first.bbox[3] - first.bbox[1])
            last_size = max(last.bbox[2] - last.bbox[0], last.bbox[3] - last.bbox[1])
            if size < 4 or not 0.5 * size <= last_size <= 2 * size:
                continue
            if math.hypot(first.center_x_px - last.center_x_px, first.center_y_px - last.center_y_px) > max(20, size * 2) * (end - start):
                continue

            centers: dict[int, tuple[float, float]] = {}
            if capture.set(cv2.CAP_PROP_POS_FRAMES, frames[start].frame_index):
                ok, image = capture.read()
                if ok and isinstance(image, np.ndarray):
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    mask = np.zeros(gray.shape, dtype=np.uint8)
                    x1, y1, x2, y2 = [round(value) for value in first.bbox]
                    mask[max(y1, 0):min(y2, gray.shape[0]), max(x1, 0):min(x2, gray.shape[1])] = 255
                    points = cv2.goodFeaturesToTrack(gray, maxCorners=25, qualityLevel=0.01, minDistance=2, mask=mask)
                    if points is not None and len(points) >= 3:
                        center = np.array([first.center_x_px, first.center_y_px], dtype=np.float32)
                        for index in range(start + 1, end + 1):
                            ok, image = capture.read()
                            if not ok:
                                break
                            next_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                                gray, next_gray, points, None, winSize=(15, 15), maxLevel=2
                            )
                            good = status.reshape(-1).astype(bool) if status is not None else []
                            if next_points is None or sum(good) < 3:
                                break
                            motion = np.median((next_points - points).reshape(-1, 2)[good], axis=0)
                            center += motion
                            centers[index] = (float(center[0]), float(center[1]))
                            points = next_points[good].reshape(-1, 1, 2)
                            gray = next_gray
            flow_confirmed = end in centers and math.hypot(
                centers[end][0] - last.center_x_px, centers[end][1] - last.center_y_px
            ) <= max(5, size * 0.6)
            for index in range(start + 1, end):
                if updated[index].selected_ball_observation or updated[index].display_ball_estimate or not updated[index].image_data_url:
                    continue
                fraction = (index - start) / (end - start)
                if flow_confirmed:
                    cx, cy = centers[index]
                    source = "lk_endpoint_confirmed_bridge"
                else:
                    cx = first.center_x_px + (last.center_x_px - first.center_x_px) * fraction
                    cy = first.center_y_px + (last.center_y_px - first.center_y_px) * fraction
                    source = "temporal_interpolation"
                width = (first.bbox[2] - first.bbox[0]) * (1 - fraction) + (last.bbox[2] - last.bbox[0]) * fraction
                height = (first.bbox[3] - first.bbox[1]) * (1 - fraction) + (last.bbox[3] - last.bbox[1]) * fraction
                updated[index] = replace(updated[index], display_ball_estimate={
                    "bbox": [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
                    "center_x_px": cx, "center_y_px": cy, "source": source,
                })
    finally:
        capture.release()
    return replace(evidence, frames=updated)


def discard_disconnected_general_prefix(
    evidence: DenseBallObservationEvidence,
) -> DenseBallObservationEvidence:
    """Keep a generic prefix only when it visibly connects to specialist-confirmed flight."""
    frames = evidence.frames
    first_confirmed = next((
        index for index, frame in enumerate(frames)
        if frame.selected_ball_observation
        and "release_ball_yolo_hi_res" in frame.selected_ball_observation.source
    ), None)
    if first_confirmed is None:
        return evidence
    earlier = [index for index in range(first_confirmed) if frames[index].selected_ball_observation]
    if not earlier:
        return evidence
    if any(frames[index].selected_ball_observation.source != "coco" for index in earlier):
        return evidence
    last_generic = earlier[-1]
    if frames[first_confirmed].frame_index - frames[last_generic].frame_index < 5:
        return evidence
    if any(
        frame.display_ball_estimate
        and frame.display_ball_estimate.get("source") == "lk_endpoint_confirmed_bridge"
        for frame in frames[last_generic + 1:first_confirmed]
    ):
        return evidence
    updated = [
        replace(
            frame, selected_ball_observation=None, confidence=None, bbox=None,
            center_x_px=None, center_y_px=None, track_membership=False,
            display_ball_estimate=None,
        ) if index < first_confirmed else frame
        for index, frame in enumerate(frames)
    ]
    removed = len(earlier)
    return replace(
        evidence, frames=updated,
        unique_selected_observation_count=evidence.unique_selected_observation_count - removed,
        missing_frame_count=evidence.missing_frame_count + removed,
        warnings=[*evidence.warnings, f"disconnected_general_prefix_removed:{removed}"],
    )


def assess_ball_trajectory_quality(
    evidence: DenseBallObservationEvidence,
    action: dict[str, Any] | None,
    measurement: Any,
) -> dict[str, Any]:
    """Separate visible shot-motion coverage from independently observed flight."""
    release = (action or {}).get("release_frame")
    deepest = (action or {}).get("deepest_knee_bend") or {}
    start = deepest.get("frame_index")
    if start is None and release is not None:
        start = max(0, int(release) - round(evidence.fps or 30))

    def coverage(first: int | None, last: int | None, allow_estimates: bool) -> dict[str, Any]:
        window = [
            frame for frame in evidence.frames
            if first is not None and last is not None and first <= frame.frame_index <= last
        ]
        direct = sum(frame.selected_ball_observation is not None for frame in window)
        verified = sum(
            frame.selected_ball_observation is None
            and frame.display_ball_estimate is not None
            and frame.display_ball_estimate.get("source") in {
                "csrt_confirmed_bridge", "csrt_hand_constrained", "lk_endpoint_confirmed_bridge"
            }
            for frame in window
        ) if allow_estimates else 0
        count = len(window)
        fraction = (direct + verified) / count if count else 0.0
        return {
            "start_frame": first, "end_frame": last,
            "frame_count": count, "direct_frame_count": direct,
            "verified_tracking_frame_count": verified,
            "coverage": round(fraction, 3),
            "passes_80_percent": count > 0 and evidence.scan_stride == 1 and fraction >= 0.8,
        }

    motion_end = release
    visibility_end_reason = None
    if start is not None and release is not None:
        before_release = [
            frame for frame in evidence.frames
            if start <= frame.frame_index <= release and frame.selected_ball_observation
        ]
        if before_release:
            last = before_release[-1]
            box = last.selected_ball_observation.bbox
            diameter = max(box[2] - box[0], box[3] - box[1])
            if (
                last.frame_index < release
                and release - last.frame_index <= max(6, round((evidence.fps or 30) * 0.3))
                and box[1] <= diameter * 0.2
                and not any(
                    frame.selected_ball_observation or frame.display_ball_estimate
                    for frame in evidence.frames
                    if last.frame_index < frame.frame_index <= release
                )
            ):
                motion_end = last.frame_index
                visibility_end_reason = "篮球从画面上边缘出画；后续帧不计入可见球路。"
    motion = coverage(start, motion_end, True)
    trusted = measurement.trusted_flight
    flight = coverage(
        trusted.start_frame if trusted else None,
        trusted.end_frame if trusted else None,
        False,
    )
    flight_ready = bool(
        trusted and flight["passes_80_percent"]
        and flight["direct_frame_count"] >= 8
        and (trusted.temporal_span_ms or 0) >= 300
    )
    post_release = [
        frame for frame in evidence.frames
        if release is not None and frame.frame_index > release
        and frame.selected_ball_observation is not None
    ]
    post_release_estimated = sum(
        frame.display_ball_estimate is not None
        for frame in evidence.frames
        if release is not None and frame.frame_index > release
    )
    post_release_displayable = False
    if len(post_release) >= 3 and (action or {}).get("release_event_status") != "UNVERIFIED_FALLBACK":
        first, last = post_release[0], post_release[-1]
        first_ball = first.selected_ball_observation
        last_ball = last.selected_ball_observation
        if first_ball is not None and last_ball is not None:
            diameter = max(
                first_ball.bbox[2] - first_ball.bbox[0],
                first_ball.bbox[3] - first_ball.bbox[1],
            )
            post_release_displayable = (
                first.frame_index - release <= round((evidence.fps or 30) * 0.75)
                and math.hypot(
                    last_ball.center_x_px - first_ball.center_x_px,
                    last_ball.center_y_px - first_ball.center_y_px,
                ) >= max(12.0, diameter)
            )
    post_release_observed = {
        "direct_frame_count": len(post_release),
        "estimated_frame_count": post_release_estimated,
        "first_frame": post_release[0].frame_index if post_release else None,
        "last_frame": post_release[-1].frame_index if post_release else None,
        "displayable": post_release_displayable,
    }
    shot_ball_points = (
        motion["direct_frame_count"] + motion["verified_tracking_frame_count"]
        + flight["direct_frame_count"]
        + (len(post_release) if post_release_displayable else 0)
    )
    if flight_ready:
        reason = None
    elif shot_ball_points == 0:
        reason = "出手前后都没有连续看清篮球，因此这次不显示球路，但身体动作仍可分析。"
    elif post_release_displayable and not trusted:
        reason = "球离手后看到了一些篮球位置，可以回看，但还不足以准确计算球速或出手角度。"
    else:
        reason = "球离手后的连续画面不足。页面会显示已经找到的球路，但不据此计算球速或出手角度。"
    return {
        "minimum_coverage": 0.8,
        "shot_motion": motion,
        "shot_motion_visibility_end_reason": visibility_end_reason,
        "free_flight": flight,
        "post_release_observed": post_release_observed,
        "flight_trajectory_ready": flight_ready,
        "reason": reason,
        "note": "虚线位置是篮球短暂消失时的估计，只用于帮助回看，不参与球速或角度计算。",
    }


def build_dense_ball_observations(
    video_path: Path,
    meta: dict[str, Any],
    keyframes: list[dict[str, Any]] | None = None,
    include_general_detector: bool = True,
) -> DenseBallObservationEvidence:
    """Collect observation evidence; it does not qualify a trajectory or metric."""
    total = int(meta.get("frame_count") or 0)
    fps = float(meta.get("fps") or 0)
    stride = (
        1 if fps > 0 and total / fps <= DENSE_BALL_FULL_SCAN_SECONDS
        else max(1, math.ceil(total / DENSE_BALL_OBSERVATION_MAX_FRAMES))
    )
    release_anchor = next(
        (int(item["frame_index"]) for item in (keyframes or [])
        if item.get("key") == "release" and item.get("frame_index") is not None),
        None,
    )
    scan_start, scan_end = 0, total
    if stride > 1 and release_anchor is not None and fps > 0:
        # A long upload still gets every frame of the one shot being analyzed.
        scan_start = max(0, release_anchor - round(3 * fps))
        scan_end = min(total, release_anchor + round(2 * fps) + 1)
        stride = 1
    warnings: list[str] = []
    if scan_start or scan_end < total:
        warnings.append("full_frame_shot_window_selected_for_long_video")
    elif stride > 1:
        warnings.append("dense_scan_stride_applied_for_long_video")
    poses = {
        int(item["frame_index"]): item.get("pose")
        for item in (keyframes or [])
        if item.get("frame_index") is not None and item.get("pose")
    }
    try:
        release_model, _, release_missing_status = get_release_ball_model()
    except Exception as exc:
        release_model, release_missing_status = None, "error"
        warnings.append(f"release_ball_detector_error:{exc}")
    if release_model is None:
        warnings.append(release_missing_status or "release_ball_detector_unavailable")

    frames: list[DenseBallFrameObservation] = []
    capture = cv2.VideoCapture(str(video_path))
    try:
        if stride == 1 and scan_start and not capture.set(cv2.CAP_PROP_POS_FRAMES, scan_start):
            raise HTTPException(status_code=400, detail=f"无法定位到视频第 {scan_start + 1} 帧，请换一段可正常播放的视频")
        for frame_index in range(scan_start, scan_end, stride):
            if stride > 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0)
            fallback = frame_index / fps if fps > 0 else None
            timestamp = timestamp_ms / 1000 if ok and (timestamp_ms > 0 or frame_index == 0) else fallback
            timestamp_source = "pts" if ok and (timestamp_ms > 0 or frame_index == 0) else "fps_fallback"
            if not ok:
                frames.append(
                    DenseBallFrameObservation(
                        frame_index=frame_index,
                        timestamp=timestamp,
                        timestamp_source=timestamp_source,
                        image_data_url=None,
                        general_ball_status="READ_FAILED",
                        release_ball_status="READ_FAILED",
                    )
                )
                continue
            general = []
            if include_general_detector:
                try:
                    general = [
                        _general_ball_candidate(item)
                        for item in detect_frame(frame)
                        if item.get("class_name") == "ball"
                    ]
                except Exception as exc:
                    if not any(item.startswith("general_ball_detector_error:") for item in warnings):
                        warnings.append(f"general_ball_detector_error:{exc}")
            try:
                release = (
                    [_release_ball_candidate(item) for item in release_ball_detections(frame, release_model)]
                    if release_model is not None
                    else []
                )
            except Exception as exc:
                release = []
                if not any(item.startswith("release_ball_detector_frame_error:") for item in warnings):
                    warnings.append(f"release_ball_detector_frame_error:{exc}")
            selected = release[0] if len(release) == 1 else None
            frames.append(
                DenseBallFrameObservation(
                    frame_index=frame_index,
                    timestamp=timestamp,
                    timestamp_source=timestamp_source,
                    image_data_url=encode_jpeg(frame, quality=70),
                    general_ball_candidates=general,
                    general_ball_status=_observation_status(len(general)),
                    release_ball_candidates=release,
                    release_ball_status=_observation_status(len(release)),
                    selected_ball_observation=selected,
                    confidence=selected.confidence if selected else None,
                    bbox=selected.bbox if selected else None,
                    center_x_px=selected.center_x_px if selected else None,
                    center_y_px=selected.center_y_px if selected else None,
                    pose=poses.get(frame_index),
                    track_membership=selected is not None,
                )
            )
    finally:
        capture.release()

    frames = select_dense_ball_track(
        frames,
        release_anchor,
        int(meta.get("width") or 0),
        int(meta.get("height") or 0),
    )
    general_fallback = any(
        item.selected_ball_observation and item.selected_ball_observation.source == "coco"
        for item in frames
    ) and not any(
        item.selected_ball_observation and "release_ball_yolo" in item.selected_ball_observation.source
        for item in frames
    )
    confirmed = 0
    if general_fallback:
        warnings.append("general_ball_temporal_fallback")
        if release_model is not None and hasattr(release_model, "predict"):
            try:
                frames, confirmed = confirm_general_track_at_high_resolution(
                    video_path, frames, release_model,
                )
                if confirmed:
                    warnings.append(f"high_resolution_specialist_confirmed:{confirmed}")
            except Exception as exc:
                warnings.append(f"high_resolution_specialist_error:{exc}")
    if stride == 1:
        try:
            frames = bridge_ball_display_track(video_path, frames, fps)
        except cv2.error as exc:
            warnings.append(f"display_tracker_error:{exc.code}")

    evidence = DenseBallObservationEvidence(
        status="ok" if frames else "insufficient_data",
        total_frame_count=total,
        scanned_frame_count=len(frames),
        fps=fps or None,
        scan_stride=stride,
        general_ball_detected_frame_count=sum(bool(item.general_ball_candidates) for item in frames),
        general_multiple_frame_count=sum(len(item.general_ball_candidates) > 1 for item in frames),
        release_ball_detected_frame_count=sum(bool(item.release_ball_candidates) for item in frames),
        release_multiple_frame_count=sum(len(item.release_ball_candidates) > 1 for item in frames),
        unique_selected_observation_count=sum(item.selected_ball_observation is not None for item in frames),
        missing_frame_count=sum(item.selected_ball_observation is None for item in frames),
        frames=frames,
        warnings=warnings,
    )
    if general_fallback and confirmed and stride == 1:
        try:
            evidence = discard_disconnected_general_prefix(
                fill_confirmed_ball_gaps(video_path, evidence)
            )
        except cv2.error:
            pass
    return evidence


def cached_dense_ball_observations(
    video_path: Path,
    meta: dict[str, Any],
    keyframes: list[dict[str, Any]],
    source_sha256: str,
) -> DenseBallObservationEvidence:
    release_path = configured_release_ball_model_path()
    model_parts = []
    for path in (MODEL_PATH, COCO_MODEL_PATH, POSE_MODEL_PATH, release_path):
        if path and path.is_file():
            stat = path.stat()
            model_parts.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
        else:
            model_parts.append(f"{path}:missing")
    key = "|".join((source_sha256, *model_parts))
    cached = dense_observation_cache.pop(key, None)
    if cached is not None:
        dense_observation_cache[key] = cached
        return restore_cached_dense_frame_images(video_path, copy.deepcopy(cached))
    evidence = build_dense_ball_observations(video_path, meta, keyframes)
    dense_observation_cache[key] = copy.deepcopy(
        replace(
            evidence,
            frames=[replace(frame, image_data_url=None) for frame in evidence.frames],
        )
    )
    while len(dense_observation_cache) > DENSE_OBSERVATION_CACHE_MAX_ITEMS:
        dense_observation_cache.pop(next(iter(dense_observation_cache)))
    return evidence


def restore_cached_dense_frame_images(
    video_path: Path,
    evidence: DenseBallObservationEvidence,
) -> DenseBallObservationEvidence:
    capture = cv2.VideoCapture(str(video_path))
    frames = []
    next_frame = None
    failed = False
    try:
        for item in evidence.frames:
            if item.general_ball_status == "READ_FAILED" and item.release_ball_status == "READ_FAILED":
                frames.append(item)
                continue
            if next_frame != item.frame_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, item.frame_index)
            ok, frame = capture.read()
            next_frame = item.frame_index + 1
            failed = failed or not ok
            frames.append(replace(
                item,
                image_data_url=encode_jpeg(frame, quality=70) if ok else None,
            ))
    finally:
        capture.release()
    warnings = list(evidence.warnings)
    if failed and "cached_frame_image_read_failed" not in warnings:
        warnings.append("cached_frame_image_read_failed")
    return replace(evidence, frames=frames, warnings=warnings)


def dense_observations_to_ball_track(
    evidence: DenseBallObservationEvidence,
    meta: dict[str, Any],
) -> BallTrackEvidence:
    frames = [
        BallTrackFrameEvidence(
            frame_index=item.frame_index,
            time_s=item.timestamp,
            detections=([
                BallTrackDetection(
                    bbox=item.selected_ball_observation.bbox,
                    center_x_px=item.selected_ball_observation.center_x_px,
                    center_y_px=item.selected_ball_observation.center_y_px,
                    confidence=item.selected_ball_observation.confidence,
                    source=item.selected_ball_observation.source,
                )
            ] if item.selected_ball_observation else []),
            bbox=item.bbox,
            center_x_px=item.center_x_px,
            center_y_px=item.center_y_px,
            confidence=item.confidence,
            source=item.selected_ball_observation.source if item.selected_ball_observation else None,
            timestamp_source=item.timestamp_source,
            status="ok" if item.selected_ball_observation else "no_detection",
        )
        for item in evidence.frames
    ]
    return BallTrackEvidence(
        status=evidence.status,
        start_frame=frames[0].frame_index if frames else None,
        end_frame=frames[-1].frame_index if frames else None,
        fps=evidence.fps,
        image_width_px=int(meta.get("width") or 0) or None,
        image_height_px=int(meta.get("height") or 0) or None,
        requested_frame_count=evidence.scanned_frame_count,
        observed_frame_count=sum(item.image_data_url is not None for item in evidence.frames),
        detection_frame_count=evidence.unique_selected_observation_count,
        missing_frame_count=evidence.missing_frame_count,
        frames=frames,
        actual_timestamps=[item.timestamp for item in evidence.frames if item.timestamp is not None],
        warnings=list(evidence.warnings),
    )


def add_measurement_membership(
    evidence: DenseBallObservationEvidence,
    measurement: Any,
) -> DenseBallObservationEvidence:
    trusted = measurement.trusted_flight
    epoch = measurement.release_state.release_epoch if measurement.release_state else None
    return replace(
        evidence,
        frames=[
            replace(
                item,
                trusted_flight_membership=bool(
                    trusted
                    and trusted.start_frame is not None
                    and trusted.end_frame is not None
                    and trusted.start_frame <= item.frame_index <= trusted.end_frame
                ),
                release_epoch_membership=bool(
                    epoch
                    and item.timestamp is not None
                    and epoch.lower_time_s is not None
                    and epoch.upper_time_s is not None
                    and epoch.lower_time_s <= item.timestamp <= epoch.upper_time_s
                ),
            )
            for item in evidence.frames
        ],
    )


def best_release_ball_detection(frame) -> dict[str, Any]:
    model, model_path, missing_status = get_release_ball_model()
    if model is None:
        return {
            "has_detection": False,
            "confidence": 0.0,
            "bbox": None,
            "status": missing_status or "model_missing",
            "model_path": str(model_path) if model_path else None,
        }

    detections = release_ball_detections(frame, model)
    best_detection = max(detections, key=lambda item: item["confidence"], default=None)

    return {
        "has_detection": best_detection is not None,
        "confidence": best_detection["confidence"] if best_detection else 0.0,
        "bbox": best_detection["bbox"] if best_detection else None,
        "status": "ok" if best_detection else "no_detection",
        "model_path": str(model_path) if model_path else None,
    }


def build_ball_track_evidence(
    video_path: Path,
    meta: dict[str, Any],
    release_frame_index: int | None,
) -> BallTrackEvidence:
    fps = float(meta.get("fps") or 0)
    image_width_px = int(meta.get("width") or 0) or None
    image_height_px = int(meta.get("height") or 0) or None
    if release_frame_index is None:
        return BallTrackEvidence(
            status="insufficient_data",
            fps=fps or None,
            image_width_px=image_width_px,
            image_height_px=image_height_px,
            reason="Pose release frame is unavailable for ball-track collection.",
        )

    max_index = max(0, int(meta["frame_count"]) - 1)
    post_release_frames = max(1, math.ceil(fps * BALL_TRACK_COLLECTION_POST_RELEASE_SECONDS))
    start = max(0, release_frame_index - BALL_TRACK_COLLECTION_PRE_RELEASE_FRAMES)
    end = min(max_index, release_frame_index + post_release_frames)
    warnings: list[str] = []
    if start > release_frame_index - BALL_TRACK_COLLECTION_PRE_RELEASE_FRAMES:
        warnings.append("collection_truncated_at_video_start")
    if end < release_frame_index + post_release_frames:
        warnings.append("collection_truncated_at_video_end")

    try:
        model, _, missing_status = get_release_ball_model()
    except Exception as exc:
        return BallTrackEvidence(
            status="error",
            start_frame=start,
            end_frame=end,
            fps=fps or None,
            image_width_px=image_width_px,
            image_height_px=image_height_px,
            requested_frame_count=end - start + 1,
            reason=str(exc),
            warnings=warnings,
        )
    if model is None:
        return BallTrackEvidence(
            status=missing_status or "model_missing",
            start_frame=start,
            end_frame=end,
            fps=fps or None,
            image_width_px=image_width_px,
            image_height_px=image_height_px,
            requested_frame_count=end - start + 1,
            reason="Release-ball detector is unavailable for continuous collection.",
            warnings=warnings,
        )

    frames: list[BallTrackFrameEvidence] = []
    actual_timestamps: list[float] = []
    observed_frame_count = 0
    detection_frame_count = 0
    for frame_index in range(start, end + 1):
        time_s, timestamp_source = frame_timestamp(video_path, frame_index, fps)
        if timestamp_source == "fps_fallback" and "timestamp_fallback_fps" not in warnings:
            warnings.append("timestamp_fallback_fps")
        try:
            frame = read_frame(video_path, frame_index)
        except Exception:
            frames.append(
                BallTrackFrameEvidence(
                    frame_index=frame_index,
                    time_s=time_s,
                    timestamp_source=timestamp_source,
                    status="read_failed",
                )
            )
            continue

        observed_frame_count += 1
        if time_s is not None:
            actual_timestamps.append(time_s)
        try:
            detected = release_ball_detections(frame, model)
        except Exception:
            frames.append(
                BallTrackFrameEvidence(
                    frame_index=frame_index,
                    time_s=time_s,
                    timestamp_source=timestamp_source,
                    status="error",
                )
            )
            continue

        detections = [
            BallTrackDetection(
                bbox=item["bbox"],
                center_x_px=(item["bbox"][0] + item["bbox"][2]) / 2,
                center_y_px=(item["bbox"][1] + item["bbox"][3]) / 2,
                confidence=item["confidence"],
                source=item["source"],
            )
            for item in detected
        ]
        if len(detections) == 1:
            detection = detections[0]
            frames.append(
                BallTrackFrameEvidence(
                    frame_index=frame_index,
                    time_s=time_s,
                    detections=detections,
                    bbox=detection.bbox,
                    center_x_px=detection.center_x_px,
                    center_y_px=detection.center_y_px,
                    confidence=detection.confidence,
                    source=detection.source,
                    timestamp_source=timestamp_source,
                    status="ok",
                )
            )
            detection_frame_count += 1
        else:
            frames.append(
                BallTrackFrameEvidence(
                    frame_index=frame_index,
                    time_s=time_s,
                    detections=detections,
                    timestamp_source=timestamp_source,
                    status="multiple_detections" if detections else "no_detection",
                )
            )
            if detections:
                detection_frame_count += 1

    requested_frame_count = end - start + 1
    missing_frame_count = requested_frame_count - detection_frame_count
    if missing_frame_count:
        warnings.append("ball_missing_in_collection_frames")
    return BallTrackEvidence(
        status="ok",
        start_frame=start,
        end_frame=end,
        fps=fps or None,
        image_width_px=image_width_px,
        image_height_px=image_height_px,
        requested_frame_count=requested_frame_count,
        observed_frame_count=observed_frame_count,
        detection_frame_count=detection_frame_count,
        missing_frame_count=missing_frame_count,
        frames=frames,
        actual_timestamps=actual_timestamps,
        warnings=warnings,
    )


def build_release_ball_evidence(
    video_path: Path,
    meta: dict[str, Any],
    release_frame_index: int,
) -> dict[str, Any]:
    evidence = base_release_ball_evidence("no_detection", release_frame_index)

    try:
        model, model_path, missing_status = get_release_ball_model()
    except Exception as exc:
        evidence["status"] = "error"
        evidence["error"] = str(exc)
        return evidence

    evidence["model_path"] = str(model_path) if model_path else None
    if model is None:
        evidence["status"] = missing_status or "model_missing"
        return evidence

    max_index = max(0, int(meta["frame_count"]) - 1)
    start = max(0, release_frame_index - RELEASE_BALL_WINDOW_RADIUS)
    end = min(max_index, release_frame_index + RELEASE_BALL_WINDOW_RADIUS)
    best_frame = None

    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame_index in range(start, end + 1):
            item = {
                "frame_index": frame_index,
                "distance_to_release": frame_index - release_frame_index,
                "confidence": 0.0,
                "bbox": None,
                "has_detection": False,
                "status": "no_detection",
            }
            try:
                ok, frame = capture.read()
                if not ok:
                    raise HTTPException(status_code=400, detail=f"无法读取视频第 {frame_index + 1} 帧，请换一段可正常播放的视频")
            except Exception as exc:
                item["status"] = "read_failed"
                item["error"] = str(exc)
                evidence["frames"].append(item)
                continue

            try:
                detected = best_release_ball_detection(frame)
            except Exception as exc:
                item["status"] = "error"
                item["error"] = str(exc)
                evidence["frames"].append(item)
                continue

            item.update(
                {
                    "confidence": detected["confidence"],
                    "bbox": detected["bbox"],
                    "has_detection": detected["has_detection"],
                    "status": detected["status"],
                }
            )
            evidence["frames"].append(item)

            if item["has_detection"]:
                if best_frame is None or item["confidence"] > best_frame["confidence"]:
                    best_frame = dict(item)
    finally:
        capture.release()

    evidence["best_frame"] = best_frame
    evidence["status"] = "ok" if best_frame is not None else "no_detection"
    return evidence


def add_dense_ball_presence_to_release_evidence(
    evidence: dict[str, Any],
    dense: DenseBallObservationEvidence,
) -> dict[str, Any]:
    """Reuse direct ball observations near the pose frame, without claiming a release event."""
    if evidence.get("status") == "ok" or evidence.get("release_frame_index") is None:
        return evidence
    release_frame = int(evidence["release_frame_index"])
    nearby = [
        frame for frame in dense.frames
        if frame.selected_ball_observation is not None
        and abs(frame.frame_index - release_frame) <= RELEASE_BALL_WINDOW_RADIUS
    ]
    if not nearby:
        return evidence
    best = min(
        nearby,
        key=lambda frame: (
            "release_ball_yolo" not in frame.selected_ball_observation.source,
            abs(frame.frame_index - release_frame),
            -frame.selected_ball_observation.confidence,
        ),
    )
    ball = best.selected_ball_observation
    item = {
        "frame_index": best.frame_index,
        "distance_to_release": best.frame_index - release_frame,
        "confidence": ball.confidence,
        "bbox": ball.bbox,
        "has_detection": True,
        "status": "ok",
        "source": ball.source,
        "evidence_scope": "ball_presence_only",
    }
    enriched = dict(evidence)
    enriched["frames"] = [
        item if frame.get("frame_index") == best.frame_index else frame
        for frame in evidence.get("frames", [])
    ]
    if not enriched["frames"]:
        enriched["frames"] = [item]
    enriched["best_frame"] = item
    enriched["status"] = "ok"
    enriched["derived_from"] = "dense_ball_observations"
    return enriched


def build_release_fusion_diagnostic(
    pose_release_frame_index: int | None,
    release_ball_evidence: dict[str, Any] | None,
    strict_event: bool = False,
) -> dict[str, Any]:
    evidence_status = (
        release_ball_evidence.get("status")
        if isinstance(release_ball_evidence, dict)
        else None
    )
    best_frame = (
        release_ball_evidence.get("best_frame")
        if isinstance(release_ball_evidence, dict)
        else None
    )
    detector_release_frame_index = (
        int(best_frame["frame_index"])
        if isinstance(best_frame, dict) and best_frame.get("frame_index") is not None
        else None
    )
    risk_flags: list[str] = []

    if pose_release_frame_index is None:
        risk_flags.append("missing_pose_release_frame")
    if evidence_status in {"model_missing", "disabled_by_missing_model", "error"}:
        risk_flags.append("detector_unavailable")
    elif evidence_status == "no_detection":
        risk_flags.append("detector_no_detection")
        risk_flags.append("missing_detector_frame")
    elif detector_release_frame_index is None:
        risk_flags.append("missing_detector_frame")

    fusion = {
        "status": "ok",
        "final_source": "pose_release",
        "pose_release_frame_index": pose_release_frame_index,
        "detector_release_frame_index": detector_release_frame_index,
        "detector_ball_frame_index": detector_release_frame_index,
        "evidence_scope": "strict_release_event" if strict_event else "ball_presence_only",
        "frame_delta": None,
        "agreement_level": "unknown",
        "reason": "",
        "risk_flags": risk_flags,
    }

    if pose_release_frame_index is None:
        fusion["status"] = "insufficient_data"
        fusion["reason"] = "pose release frame is missing; keeping existing release behavior"
        return fusion
    if evidence_status in {"model_missing", "disabled_by_missing_model", "error"}:
        fusion["status"] = "detector_unavailable"
        fusion["reason"] = (
            f"detector unavailable ({evidence_status or 'unknown'}); keeping pose-based release"
        )
        return fusion
    if evidence_status == "no_detection":
        fusion["status"] = "insufficient_data"
        fusion["reason"] = "detector found no release-ball detection in the release window; keeping pose-based release"
        return fusion
    if detector_release_frame_index is None:
        fusion["status"] = "insufficient_data"
        fusion["reason"] = "detector returned no best frame; keeping pose-based release"
        return fusion

    frame_delta = detector_release_frame_index - pose_release_frame_index
    absolute_delta = abs(frame_delta)
    fusion["frame_delta"] = frame_delta
    if not strict_event:
        fusion["status"] = "insufficient_data"
        fusion["agreement_level"] = "release_event_unverified"
        fusion["reason"] = (
            f"系统只在预计的出手画面附近看到了篮球（相距 {absolute_delta} 帧），"
            "还不能确认球在哪一帧离手。"
        )
        fusion["risk_flags"].append("release_event_unverified")
        return fusion
    if frame_delta == 0:
        fusion["agreement_level"] = "exact_agreement"
        fusion["reason"] = "detector agrees with pose release frame"
    elif absolute_delta <= 1:
        fusion["agreement_level"] = "near_agreement_1"
        fusion["reason"] = "detector is near pose release frame within 1 frame"
    elif absolute_delta <= 3:
        fusion["agreement_level"] = "near_agreement_3"
        fusion["reason"] = "detector is near pose release frame within 3 frames"
    else:
        fusion["agreement_level"] = "disagreement"
        fusion["reason"] = (
            f"detector differs from pose release frame by {absolute_delta} frames; "
            "keeping pose-based release for safety"
        )
        fusion["risk_flags"].append("detector_pose_disagreement")
    return fusion


def quality_checks(meta: dict[str, Any]) -> list[dict[str, str]]:
    duration = float(meta["duration"])
    width = int(meta["width"])
    height = int(meta["height"])
    fps = float(meta["fps"])
    return [
        {
            "title": "视频长度",
            "detail": f"{duration:.1f} 秒；建议一条视频只保留 3–10 秒的一次完整投篮。",
            "state": "ok" if 3 <= duration <= 10 else "warn",
            "label": "合格" if 3 <= duration <= 10 else "需复查",
        },
        {
            "title": "画面方向",
            "detail": f"{width} × {height}；横屏更容易同时拍到球员、篮球和篮筐，竖屏也可以先分析身体动作。",
            "state": "ok" if width >= height else "warn",
            "label": "横屏" if width >= height else "竖屏",
        },
        {
            "title": "帧率",
            "detail": (
                f"{fps:.1f} fps；帧率较高，更容易看清离手瞬间。"
                if fps >= 55 else f"{fps:.1f} fps；可以分析主要动作，60 fps 以上更容易看清离手瞬间。"
            ),
            "state": "ok" if fps >= 24 else "warn",
            "label": "较清楚" if fps >= 55 else "可用" if fps >= 24 else "较低",
        },
    ]


def summarize_metrics(frames: list[dict[str, Any]]) -> list[dict[str, str]]:
    counts = {name: 0 for name in CLASS_NAMES}
    pose_frames = 0
    visible_keypoints = []
    for frame in frames:
        for detection in frame["detections"]:
            counts[detection["class_name"]] = counts.get(detection["class_name"], 0) + 1
        if frame.get("pose"):
            pose_frames += 1
            visible_keypoints.append(frame["pose"]["metrics"].get("visible_keypoints", 0))

    release = next((frame for frame in frames if frame["key"] == "release"), None)
    dip = next((frame for frame in frames if frame["key"] == "dip"), None)
    follow = next((frame for frame in frames if frame["key"] == "follow_through"), None)

    metrics = [
        {
            "title": "人体姿态",
            "detail": f"5 个关键画面中，有 {pose_frames} 帧看到了人体；平均每帧看清 {sum(visible_keypoints) / max(len(visible_keypoints), 1):.1f}/17 个身体关键点。",
            "state": "ok" if pose_frames else "warn",
            "label": "已接入" if pose_frames else "未检出",
        },
        {
            "title": "篮球检测",
            "detail": f"关键画面中共找到 {counts.get('ball', 0)} 个可能的篮球位置。",
            "state": "ok" if counts.get("ball", 0) else "warn",
            "label": "已检测" if counts.get("ball", 0) else "未检出",
        },
        {
            "title": "篮筐检测",
            "detail": f"关键画面中共找到 {counts.get('rim', 0)} 个可能的篮筐位置。",
            "state": "ok" if counts.get("rim", 0) else "warn",
            "label": "已检测" if counts.get("rim", 0) else "未检出",
        },
        {
            "title": "球员检测",
            "detail": f"关键画面中共找到 {counts.get('player', 0)} 个球员位置。",
            "state": "ok" if counts.get("player", 0) else "warn",
            "label": "已检测" if counts.get("player", 0) else "未检出",
        },
    ]

    if release and release.get("pose"):
        item = release["pose"]["metrics"]
        elbow = item.get("shooting_elbow_angle")
        side = item.get("shooting_side") or "unknown"
        metrics.append(
            {
                "title": "出手帧肘角",
                "detail": f"球离手时，系统估计投篮侧为 {side}，手肘角度约为 {elbow}°。这个数值只用于动作观察。",
                "state": "ok" if elbow else "warn",
                "label": "已估算" if elbow else "不足",
            }
        )

    if dip and dip.get("pose"):
        item = dip["pose"]["metrics"]
        knee = item.get("min_knee_angle")
        metrics.append(
            {
                "title": "下沉帧膝角",
                "detail": f"下沉时的最小膝盖角度约为 {knee}°；角度越小，表示膝盖弯曲得越多。",
                "state": "ok" if knee else "warn",
                "label": "已估算" if knee else "不足",
            }
        )

    if follow and follow.get("pose"):
        item = follow["pose"]["metrics"]
        lean = item.get("torso_lean_deg")
        metrics.append(
            {
                "title": "上身倾斜",
                "detail": f"随挥时，上身相对竖直方向倾斜约 {lean}°。",
                "state": "ok" if lean is not None else "warn",
                "label": "已估算" if lean is not None else "不足",
            }
        )

    metrics.append(
        {
            "title": "模型说明",
            "detail": "当前已接入 YOLO pose 骨架检测；动作阶段仍按固定比例抽帧，下一步要自动识别 release/follow-through。",
            "state": "warn",
            "label": "实验版",
        }
    )
    return metrics


def quality_checks_v2(
    meta: dict[str, Any], camera: dict[str, Any] | None = None,
    timing_quality: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    duration = float(meta["duration"])
    width = int(meta["width"])
    height = int(meta["height"])
    fps = float(meta["fps"])
    items = [
        {
            "title": "视频长度",
            "detail": f"{duration:.1f} 秒；建议一条视频只保留 3–10 秒的一次完整投篮。",
            "state": "ok" if 3 <= duration <= 10 else "warn",
            "label": "合格" if 3 <= duration <= 10 else "需复查",
        },
        {
            "title": "画面方向",
            "detail": f"{width} × {height}；横屏更容易同时拍到球员、篮球和篮筐。",
            "state": "ok" if width >= height else "warn",
            "label": "横屏" if width >= height else "竖屏",
        },
        {
            "title": "帧率",
            "detail": (
                f"{fps:.1f} fps；帧率较高，更容易看清离手瞬间。"
                if fps >= 55 else f"{fps:.1f} fps；可以分析主要动作，60 fps 以上更容易看清离手瞬间。"
            ),
            "state": "ok" if fps >= 24 else "warn",
            "label": "较清楚" if fps >= 55 else "可用" if fps >= 24 else "较低",
        },
    ]
    if timing_quality and not timing_quality.get("supports_physical_timing"):
        items.append({
            "title": "视频时间轴",
            "detail": "检测到长时间定格或重复画面；仍可回看空间位置，但不换算毫秒、速度或腿手协调时序。",
            "state": "warn",
            "label": "时序暂停",
        })
    if camera:
        items.append(
            {
                "title": "拍摄机位",
                "detail": f"系统判断为{camera['view_label']}，判断把握为 {camera['confidence']:.0%}。{camera['warning']}",
                "state": "ok" if camera["angle_reliability"] == "medium" else "warn",
                "label": camera["angle_reliability_label"],
            }
        )
    return items


def summarize_metrics_v2(frames: list[dict[str, Any]], camera: dict[str, Any] | None = None) -> list[dict[str, str]]:
    counts = {name: 0 for name in CLASS_NAMES}
    pose_frames = 0
    visible_keypoints = []
    for frame in frames:
        for detection in frame["detections"]:
            counts[detection["class_name"]] = counts.get(detection["class_name"], 0) + 1
        if frame.get("pose"):
            pose_frames += 1
            visible_keypoints.append(frame["pose"]["metrics"].get("visible_keypoints", 0))

    release = next((frame for frame in frames if frame["key"] == "release"), None)
    dip = next((frame for frame in frames if frame["key"] == "dip"), None)
    follow = next((frame for frame in frames if frame["key"] == "follow_through"), None)

    metrics = [
        {
            "title": "人体骨架",
            "detail": f"{len(frames)} 个关键画面中，有 {pose_frames} 帧标出了身体位置；这些画面平均标出 {sum(visible_keypoints) / max(len(visible_keypoints), 1):.1f}/17 个身体关键点。",
            "state": "ok" if pose_frames else "warn",
            "label": "已接入" if pose_frames else "未检出",
        },
        {
            "title": "篮球检测",
            "detail": f"关键画面中共找到 {counts.get('ball', 0)} 个可能的篮球位置。",
            "state": "ok" if counts.get("ball", 0) else "warn",
            "label": "已检出" if counts.get("ball", 0) else "未检出",
        },
        {
            "title": "篮筐检测",
            "detail": f"关键画面中共找到 {counts.get('rim', 0)} 个可能的篮筐位置。",
            "state": "ok" if counts.get("rim", 0) else "warn",
            "label": "已检出" if counts.get("rim", 0) else "未检出",
        },
        {
            "title": "球员检测",
            "detail": f"关键画面中共找到 {counts.get('player', 0)} 个球员位置。",
            "state": "ok" if counts.get("player", 0) else "warn",
            "label": "已检出" if counts.get("player", 0) else "未检出",
        },
    ]

    if camera:
        metrics.append(
            {
                "title": "关节角度是否可参考",
                "detail": f"拍摄方向估计为{camera['view_label']}，角度的参考价值{camera['angle_reliability_label']}。这里量的是画面中的夹角，真实的三维关节角度还需要其他测量。",
                "state": "ok" if camera["angle_reliability"] == "medium" else "warn",
                "label": camera["angle_reliability_label"],
            }
        )

    if release and release.get("pose"):
        item = release["pose"]["metrics"]
        elbow = item.get("shooting_elbow_angle")
        side = {"right": "右手", "left": "左手"}.get(item.get("shooting_side"))
        metrics.append(
            {
                "title": "出手帧肘角",
                "detail": (
                    (f"投篮手看起来是{side}；" if side else "投篮手是哪一侧还没看准；")
                    + f"出手画面里的肘部夹角约 {elbow}°。"
                    if elbow is not None else "出手时的手肘没有看清，暂时量不准夹角。"
                ),
                "state": "ok" if elbow else "warn",
                "label": "已估算" if elbow else "不足",
            }
        )

    if dip and dip.get("pose"):
        item = dip["pose"]["metrics"]
        knee = item.get("min_knee_angle")
        metrics.append(
            {
                "title": "下沉帧膝角",
                "detail": f"下沉时的最小膝盖角度约为 {knee}°；角度越小，表示膝盖弯曲得越多。" if knee is not None else "下蹲时的膝盖没有看清，暂时量不准夹角。",
                "state": "ok" if knee else "warn",
                "label": "已估算" if knee else "不足",
            }
        )

    if follow and follow.get("pose"):
        item = follow["pose"]["metrics"]
        lean = item.get("torso_lean_deg")
        metrics.append(
            {
                "title": "上身倾斜",
                "detail": f"随挥时，上身相对画面竖直方向倾斜约 {lean}°。" if lean is not None else "随挥时的肩膀和髋部没有看清，暂时量不准上身倾斜。",
                "state": "ok" if lean is not None else "warn",
                "label": "已估算" if lean is not None else "不足",
            }
        )

    metrics.append(
        {
            "title": "模型说明",
            "detail": "身体标记用于对照画面中的动作；关节位置和动作时刻仍可能有偏差，可以逐帧回看。具体模型与版本见原始记录。",
            "state": "warn",
            "label": "实验版",
        }
    )
    return metrics


@app.get("/api/health")
def health() -> dict[str, Any]:
    release_model_path = configured_release_ball_model_path()
    coco_model_exists = COCO_MODEL_PATH.exists()
    pose_model_exists = POSE_MODEL_PATH.exists()
    return {
        "ok": coco_model_exists and pose_model_exists,
        "model_exists": MODEL_PATH.exists(),
        "coco_model_exists": coco_model_exists,
        "pose_model_exists": pose_model_exists,
        "p_eye_v3_enabled": p_eye_v3_enabled(),
        "p_eye_v3_runner_exists": P_EYE_V3_RUNNER.exists(),
        "release_ball_detector_enabled": release_ball_detector_enabled(),
        "release_ball_model_exists": bool(release_model_path and release_model_path.exists()),
        "analysis_mode": "research" if p_eye_v3_enabled() else "interactive",
        "coach_agent": coach_agent_status(),
    }


@app.post("/api/coach")
def coach_agent(evidence: dict[str, Any]) -> dict[str, Any]:
    try:
        return request_coach_decision(evidence)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except CoachAgentConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except CoachAgentError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


async def save_uploaded_video(
    file: UploadFile,
    fallback_name: str,
    too_large_detail: str,
    max_bytes: int = 250 * 1024 * 1024,
) -> tuple[Path, str]:
    suffix = Path(file.filename or fallback_name).suffix or ".mp4"
    upload_digest = hashlib.sha256()
    total_bytes = 0
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = Path(temp_file.name)
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(status_code=413, detail=too_large_detail)
                temp_file.write(chunk)
                upload_digest.update(chunk)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return temp_path, upload_digest.hexdigest()


async def cleanup_uploaded_video(file: UploadFile, temp_path: Path | None) -> None:
    """Remove the derived upload even when closing the request body fails."""
    try:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    finally:
        await file.close()


@app.post("/api/analyze")
async def analyze_video(file: UploadFile = File(...)) -> dict[str, Any]:
    async with basketball_analysis_lock:
        return await _analyze_video(file)


async def _analyze_video(file: UploadFile) -> dict[str, Any]:
    temp_path: Path | None = None
    try:
        temp_path, source_sha256 = await save_uploaded_video(
            file,
            "upload.mp4",
            "视频超过 250 MB，请裁成 3–10 秒后再上传",
        )
        meta = video_metadata(temp_path)
        if meta["frame_count"] <= 0:
            raise HTTPException(status_code=400, detail="视频中没有可读取的画面")
        timing_quality = assess_video_timing_quality(temp_path, meta)

        frames: list[dict[str, Any]] = []
        frame_indices = candidate_frame_indices(temp_path, meta)
        ratio_fallback = (
            frame_indices["release"].get("selection_method") == "fallback_ratio"
            and not p_eye_v3_enabled()
        )
        for item in FRAME_PLAN:
            frame_selection = frame_indices[item["key"]]
            frame_index = frame_selection["frame_index"]
            frame = read_frame(temp_path, frame_index)
            detections = detect_frame(frame)
            pose = detect_pose(frame)
            annotated = draw_pose(draw_detections(frame, detections), pose)
            frames.append(
                {
                    "key": item["key"],
                    "label": f"动作参考帧 {len(frames) + 1}" if ratio_fallback else item["label"],
                    "time": frame_index / meta["fps"] if meta["fps"] else 0,
                    "frame_index": frame_index,
                    "dataUrl": encode_jpeg(annotated),
                    "detections": detections,
                    "pose": pose,
                    "selection_method": frame_selection.get("selection_method"),
                    "confidence": frame_selection.get("confidence"),
                    "evidence": frame_selection.get("evidence"),
                }
            )

        camera = estimate_camera_view(frames)
        response = {
            "metadata": meta,
            "camera": camera,
            "quality": quality_checks_v2(meta, camera, timing_quality),
            "timing_quality": timing_quality,
            "frames": frames,
            "metrics": summarize_metrics_v2(frames, camera),
            "analysis_provenance": {
                "report_schema_version": ANALYSIS_SCHEMA_VERSION,
                "action_measurement_version": ACTION_MEASUREMENT_VERSION,
                "diagnostic_ruleset_version": DIAGNOSTIC_RULESET_VERSION,
                "coordination_analysis_version": COORDINATION_ANALYSIS_VERSION,
                "source_fingerprint": source_sha256[:12],
                "pose_model": POSE_MODEL_PATH.name,
                "release_ball_model": (
                    configured_release_ball_model_path().name
                    if configured_release_ball_model_path() else None
                ),
                "release_ball_detector_requested": release_ball_detector_enabled(),
                "research_eye_requested": p_eye_v3_enabled(),
            },
        }
        if ratio_fallback:
            response["metrics"] = [
                item for item in response["metrics"]
                if item["title"] not in {"出手帧肘角", "下沉帧膝角", "上身倾斜"}
            ]
        release = next((frame for frame in frames if frame["key"] == "release"), None)
        if release:
            release_ball_evidence = build_release_ball_evidence(
                temp_path,
                meta,
                int(release["frame_index"]),
            )
        else:
            release_ball_evidence = base_release_ball_evidence("no_release_frame")
        response["release_ball_evidence"] = release_ball_evidence
        release_fusion = build_release_fusion_diagnostic(
            int(release["frame_index"]) if release else None,
            release_ball_evidence,
        )
        response["release_fusion"] = release_fusion
        dense_ball_observations = cached_dense_ball_observations(
            temp_path, meta, frames, source_sha256
        )
        advanced_eye = None
        local_fallback = None
        if p_eye_v3_enabled():
            try:
                pose_release = int(release["frame_index"]) if release else None
                local_fallback = build_product_action_sequence(temp_path, meta, pose_release, dense_ball_observations)
                product_pose_frames = [
                    {'frame_index': item.frame_index, 'pose': item.pose}
                    for item in local_fallback[0].frames if item.pose
                ]
                release_cached_inference_models()
                advanced_eye = await run_in_threadpool(
                    run_p_eye_v3,
                    temp_path, source_sha256, pose_release,
                    release.get("pose") if release else None,
                    product_pose_frames,
                )
                strict_local_release = None
                if p_eye_v3_product_usable(advanced_eye) and p_eye_anchor_release_mismatch(
                    advanced_eye, pose_release,
                ):
                    local_fallback = build_product_action_sequence(
                        temp_path, meta, pose_release, dense_ball_observations,
                    )
                    local_recovery = local_fallback[1].get("release_recovery") or {}
                    if local_recovery.get("source") in {
                        "dense_hand_linked_direct_separation",
                        "dense_hand_linked_local_flight",
                    }:
                        strict_local_release = local_recovery.get("release_frame")
                if p_eye_v3_product_usable(advanced_eye) and p_eye_anchor_release_mismatch(
                    advanced_eye, pose_release, strict_local_release,
                ):
                    advanced_eye = {
                        **advanced_eye,
                        "status": "V3_ANCHOR_RELEASE_MISMATCH",
                        "qualification": {
                            **advanced_eye.get("qualification", {}),
                            "status": "WITHHELD",
                            "reason": "strict_release_far_from_strong_ball_anchor",
                        },
                    }
                if p_eye_v3_product_usable(advanced_eye) and p_eye_pre_release_identity_discontinuity(advanced_eye):
                    advanced_eye = {
                        **advanced_eye,
                        "status": "V3_BALL_IDENTITY_DISCONTINUITY",
                        "qualification": {
                            **advanced_eye.get("qualification", {}),
                            "status": "WITHHELD",
                            "reason": "multiple_implausible_ball_jumps_before_release",
                        },
                    }
                if p_eye_v3_product_usable(advanced_eye):
                    release_index = advanced_eye.get("strict_release_frame")
                    eye_release_pose = next((item.get("pose") for item in advanced_eye.get("pose_track") or []
                                             if item.get("frame_index") == release_index), None)
                    if eye_release_pose and int(eye_release_pose.get("person_count") or 0) >= 2:
                        identity_check = p_eye_shooter_pose_mismatch(
                            advanced_eye, detect_pose(read_frame(temp_path, int(release_index)))
                        )
                        if identity_check and identity_check["status"] == "MISMATCH":
                            advanced_eye = {
                                **advanced_eye,
                                "status": "V3_SHOOTER_IDENTITY_MISMATCH",
                                "qualification": {
                                    **advanced_eye.get("qualification", {}),
                                    "status": "WITHHELD",
                                    "reason": "research_track_follows_different_visible_player",
                                },
                                "shooter_identity_check": identity_check,
                            }
                if p_eye_v3_product_usable(advanced_eye):
                    dense_ball_observations = apply_p_eye_v3_to_dense(
                        dense_ball_observations,
                        advanced_eye,
                    )
                    if dense_ball_observations.scan_stride == 1:
                        try:
                            dense_ball_observations = fill_confirmed_ball_gaps(
                                temp_path, dense_ball_observations,
                            )
                        except cv2.error:
                            pass  # Display-only bridges must never replace research-eye evidence.
                    apply_p_eye_to_keyframes(
                        temp_path, frames, advanced_eye, float(meta.get("fps") or 0)
                    )
            except Exception as exc:
                advanced_eye = {
                    "method": "P_EYE_RECOVERY_V3_GAP_AWARE_TAPNEXT_V2",
                    "status": "ERROR_FALLBACK_TO_LEGACY_EYE",
                    "production_eligible": False,
                    "error": p_eye_failure_message(exc),
                }
        response["p_eye"] = advanced_eye
        advanced_eye_applied = bool(
            p_eye_v3_product_usable(advanced_eye)
            and advanced_eye.get("track") is not None
        )
        if advanced_eye_applied:
            advanced_eye = enrich_weak_p_eye_pose_track(temp_path, advanced_eye)
            response["p_eye"] = advanced_eye
            camera = estimate_camera_view(frames)
            response["camera"] = camera
            response["quality"] = quality_checks_v2(meta, camera, timing_quality)
            response["metrics"] = summarize_metrics_v2(frames, camera)
            action = analyze_action_sequence(
                advanced_eye,
                float(meta.get("fps") or 0),
                float(meta.get("height") or 0),
            )
            action = withhold_clear_non_shot(action, advanced_eye)
            advanced_eye, action = recover_later_shot_event(
                action,
                advanced_eye,
                (
                    int(release_ball_evidence["release_frame_index"])
                    if release_ball_evidence.get("release_frame_index") is not None
                    else None
                ),
                release_ball_evidence,
                float(meta.get("fps") or 0),
                float(meta.get("height") or 0),
            )
            action = apply_p_eye_release_semantics(
                action, advanced_eye, float(meta.get("fps") or 0)
            )
            action = apply_timing_quality(action, timing_quality)
            response["p_eye"] = advanced_eye
            response["action_sequence"] = action
            if action.get("status") == "AVAILABLE":
                timing_available = bool(timing_quality.get("supports_physical_timing"))
                knee = action.get("peak_knee_extension")
                elbow = action.get("peak_elbow_extension")
                deepest = action.get("deepest_knee_bend")
                phases = action.get("phases") or []
                interval_release = (
                    action.get("release_event_status") == "CONFIRMED_P_EYE_INTERVAL"
                )
                release_sample_label = (
                    "确认自由飞行的区间上界帧" if interval_release else "球离手时"
                )
                response["metrics"].extend([
                    {
                        "title": "动作过程",
                        "detail": "；".join(
                            f"{item['label']} {item['start_frame'] + 1}–{item['end_frame'] + 1} 帧"
                            for item in phases
                        ),
                        "state": "ok" if phases else "warn",
                        "label": "回看动作顺序" if phases else "没有看清",
                    },
                    {
                        "title": "下沉最低点",
                        "detail": (
                            f"膝盖角度最小约为 {deepest['angle_deg']:.1f}°，"
                            f"发生在出手前 {abs(deepest['relative_to_release_ms'])} ms。"
                            if deepest and timing_available
                            and deepest.get("relative_to_release_ms") is not None
                            else (
                                f"膝盖角度最小约为 {deepest['angle_deg']:.1f}°，"
                                f"发生在离手区间前约 "
                                f"{abs(deepest['relative_to_release_ms_range'][1])}–"
                                f"{abs(deepest['relative_to_release_ms_range'][0])} ms。"
                            )
                            if deepest and timing_available
                            and deepest.get("relative_to_release_ms_range")
                            else f"膝盖角度最小约为 {deepest['angle_deg']:.1f}°；视频时间轴不可信，不换算毫秒。"
                            if deepest else "没有连续看清下沉到最低点的过程。"
                        ),
                        "state": "ok" if deepest else "warn",
                        "label": "已找到" if deepest else "没有看清",
                    },
                    {
                        "title": "腿部和投篮臂的先后顺序",
                        "detail": (
                            f"腿部主要伸展出现在球离手{ knee['relative_to_release_ms']:+d} ms，"
                            f"投篮臂主要伸展出现在球离手{ elbow['relative_to_release_ms']:+d} ms；"
                            f"两者相隔 {action['knee_to_elbow_peak_ms']:+d} ms。"
                            if knee and elbow and timing_available
                            and knee.get("relative_to_release_ms") is not None
                            and elbow.get("relative_to_release_ms") is not None
                            else (
                                f"腿部主要伸展相对离手区间约为 "
                                f"{knee['relative_to_release_ms_range'][0]:+d}～"
                                f"{knee['relative_to_release_ms_range'][1]:+d} ms，"
                                f"投篮臂约为 {elbow['relative_to_release_ms_range'][0]:+d}～"
                                f"{elbow['relative_to_release_ms_range'][1]:+d} ms；"
                                f"两者相隔 {action['knee_to_elbow_peak_ms']:+d} ms。"
                            )
                            if knee and elbow and timing_available
                            and knee.get("relative_to_release_ms_range")
                            and elbow.get("relative_to_release_ms_range")
                            else "视频时间轴包含定格或重复画面，暂不比较腿部和投篮臂的时序。"
                            if knee and elbow else "没有稳定测出腿部和投篮臂的先后关系。"
                        ),
                        "state": "ok" if knee and elbow and timing_available else "warn",
                        "label": "已测出" if knee and elbow and timing_available else "时序暂停" if knee and elbow else "没有看清",
                    },
                    {
                        "title": (
                            "确认自由飞行帧与手腕的距离"
                            if interval_release else "球离手时与手腕的距离"
                        ),
                        "detail": (
                            f"{release_sample_label}，球心到投篮手腕的距离约为画面中身体高度的 "
                            f"{action['hand_ball_distance_body_heights_at_release']:.3f}。"
                            if action.get("hand_ball_distance_body_heights_at_release") is not None
                            else f"{release_sample_label}，没有同时看清手腕和篮球。"
                        ),
                        "state": "ok" if action.get("hand_ball_distance_body_heights_at_release") is not None else "warn",
                        "label": "已测出" if action.get("hand_ball_distance_body_heights_at_release") is not None else "没有看清",
                    },
                    {
                        "title": (
                            "确认自由飞行帧的球心高度"
                            if interval_release else "球离手时的高度"
                        ),
                        "detail": (
                            f"{release_sample_label}的球心高度约为画面中身体高度的 {action['release_height_body_heights']:.3f} 倍。"
                            if action.get("release_height_body_heights") is not None
                            else "缺少可用的出手高度证据。"
                        ),
                        "state": "ok" if action.get("release_height_body_heights") is not None else "warn",
                        "label": "已测出" if action.get("release_height_body_heights") is not None else "没有看清",
                    },
                    {
                        "title": "球离手和身体最高点",
                        "detail": (
                            f"身体最高点出现在球离手{action['pelvis_apex']['relative_to_release_ms']:+d} ms。"
                            if action.get("pelvis_apex") and timing_available
                            and action["pelvis_apex"].get("relative_to_release_ms") is not None
                            else (
                                f"身体最高点相对离手区间约为 "
                                f"{action['pelvis_apex']['relative_to_release_ms_range'][0]:+d}～"
                                f"{action['pelvis_apex']['relative_to_release_ms_range'][1]:+d} ms。"
                            )
                            if action.get("pelvis_apex") and timing_available
                            and action["pelvis_apex"].get("relative_to_release_ms_range")
                            else f"身体最高点位于第 {action['pelvis_apex']['frame_index']} 帧；视频时间轴不可信，不换算毫秒。"
                            if action.get("pelvis_apex") else "缺少稳定的身体最高点证据。"
                        ),
                        "state": "ok" if action.get("pelvis_apex") else "warn",
                        "label": "已测出" if action.get("pelvis_apex") and timing_available else "逐帧可看" if action.get("pelvis_apex") else "没有看清",
                    },
                    {
                        "title": "蓄力到确认自由飞行帧" if interval_release else "蓄力到出手",
                        "detail": (
                            f"篮球从下沉最低位置到{release_sample_label}，上移约为画面中身体高度的 {action['ball_lift_body_heights']:.3f} 倍；"
                            f"同时身体横向移动约为身高的 {action['loading_to_release_pelvis_sway_body_heights']:.3f} 倍。"
                            if action.get("ball_lift_body_heights") is not None and action.get("loading_to_release_pelvis_sway_body_heights") is not None
                            else "没有连续看清从下沉到出手的身体和篮球。"
                        ),
                        "state": "ok" if action.get("ball_lift_body_heights") is not None else "warn",
                        "label": "已测出" if action.get("ball_lift_body_heights") is not None else "没有看清",
                    },
                    {
                        "title": (
                            "蓄力到确认自由飞行帧的伸展幅度"
                            if interval_release else "腿部和投篮臂的伸展幅度"
                        ),
                        "detail": (
                            f"从下沉最低点到{release_sample_label}，膝盖角度增加约 {action['loading_to_release_motion']['knee_extension_deg']:.1f}°，"
                            f"投篮肘角度增加约 {action['loading_to_release_motion']['elbow_extension_deg']:.1f}°。"
                            if all((action.get("loading_to_release_motion") or {}).get(key) is not None
                                   for key in ("knee_extension_deg", "elbow_extension_deg"))
                            else "没有连续看清腿部和投篮臂的角度变化。"
                        ),
                        "state": "ok" if all((action.get("loading_to_release_motion") or {}).get(key) is not None
                                               for key in ("knee_extension_deg", "elbow_extension_deg")) else "warn",
                        "label": "已测出" if all((action.get("loading_to_release_motion") or {}).get(key) is not None
                                                    for key in ("knee_extension_deg", "elbow_extension_deg")) else "证据不足",
                    },
                    {
                        "title": (
                            "蓄力到确认自由飞行帧的上身变化"
                            if interval_release else "上身姿态变化"
                        ),
                        "detail": (
                            f"从下沉最低点到{release_sample_label}，上身倾斜变化约 {abs(action['loading_to_release_torso_lean_change_deg']):.1f}°。"
                            if action.get("loading_to_release_torso_lean_change_deg") is not None
                            else "没有连续看清从下沉到出手的上身姿态。"
                        ),
                        "state": "ok" if action.get("loading_to_release_torso_lean_change_deg") is not None else "warn",
                        "label": "已测出" if action.get("loading_to_release_torso_lean_change_deg") is not None else "没有看清",
                    },
                    {
                        "title": "随挥保持",
                        "detail": (
                            f"{'离手区间后约' if interval_release else '出手后'} "
                            f"{action['follow_through_arm_evidence']['window_ms'][0]}–"
                            f"{action['follow_through_arm_evidence']['window_ms'][1]} ms 内，投篮手腕保持在肩膀上方的画面占 "
                            f"{action['follow_through_arm_evidence']['wrist_above_shoulder_fraction']:.0%}；"
                            f"手肘角度中间值为 {action['follow_through_arm_evidence']['median_elbow_angle_deg']:.1f}°。"
                            if action.get("follow_through_arm_evidence") and timing_available
                            else "离手后的投篮手臂仍可逐帧回看；视频时间轴不可信，不换算持续时间。"
                            if action.get("follow_through_arm_evidence") else "球离手后没有连续看清投篮手臂。"
                        ),
                        "state": "ok" if action.get("follow_through_arm_evidence") else "warn",
                        "label": "已测出" if action.get("follow_through_arm_evidence") and timing_available else "逐帧可看" if action.get("follow_through_arm_evidence") else "没有看清",
                    },
                ])
        else:
            if local_fallback is not None:
                dense_ball_observations, action = local_fallback
            else:
                dense_ball_observations, action = build_product_action_sequence(
                    temp_path,
                    meta,
                    int(release["frame_index"]) if release else None,
                    dense_ball_observations,
                )
            if ratio_fallback and not action.get("release_recovery"):
                action["release_event_status"] = "UNVERIFIED_FALLBACK"
                if action.get("status") == "AVAILABLE":
                    action.update(
                        reason="这段视频还没看清球在哪一帧离手；所选画面只用于回看身体动作和可能的篮球位置。",
                        phases=[],
                    )
            if dense_ball_observations.scan_stride == 1:
                try:
                    dense_ball_observations = estimate_handheld_ball_prefix(
                        temp_path,
                        dense_ball_observations,
                        int(release["frame_index"]) if release else None,
                    )
                except cv2.error:
                    pass  # Optional display estimates must never block the report.
                try:
                    dense_ball_observations = fill_confirmed_ball_gaps(
                        temp_path, dense_ball_observations,
                    )
                except cv2.error:
                    pass  # A failed visual bridge cannot change measured observations.
            action = apply_timing_quality(action, timing_quality)
            response["action_sequence"] = action
        if release:
            release_ball_evidence = add_dense_ball_presence_to_release_evidence(
                release_ball_evidence, dense_ball_observations,
            )
            response["release_ball_evidence"] = release_ball_evidence
            release_fusion = build_release_fusion_diagnostic(
                int(release["frame_index"]), release_ball_evidence,
            )
        ball_track_evidence = (
            p_eye_v3_to_ball_track(advanced_eye, meta)
            if advanced_eye_applied
            else dense_observations_to_ball_track(dense_ball_observations, meta)
        )
        p_eye_epoch = p_eye_release_epoch(advanced_eye) if advanced_eye_applied else None
        if advanced_eye_applied and advanced_eye.get("strict_release_frame") is not None:
            release_fusion = build_p_eye_release_fusion(
                advanced_eye, int(release["frame_index"]) if release else None,
            )
        elif action.get("release_recovery"):
            recovered_release = int(action["release_recovery"]["release_frame"])
            if release:
                recovered_image = read_frame(temp_path, recovered_release)
                recovered_detections = detect_frame(recovered_image)
                recovered_pose = next(
                    (
                        frame.pose for frame in dense_ball_observations.frames
                        if frame.frame_index == recovered_release and frame.pose
                    ),
                    detect_pose(recovered_image),
                )
                release.update(
                    frame_index=recovered_release,
                    time=recovered_release / float(meta["fps"]),
                    dataUrl=encode_jpeg(
                        draw_pose(
                            draw_detections(recovered_image, recovered_detections),
                            recovered_pose,
                        )
                    ),
                    detections=recovered_detections,
                    pose=recovered_pose,
                    selection_method=action["release_recovery"]["source"],
                    confidence=0.85,
                    evidence=action["release_recovery"],
                )
            release_fusion = build_release_fusion_diagnostic(
                int(action["release_recovery"]["pose_release_frame"]),
                {"status": "ok", "best_frame": {"frame_index": recovered_release}},
                strict_event=True,
            )
            release_fusion.update(
                final_source=action["release_recovery"]["source"],
                final_release_frame_index=recovered_release,
                reason=(
                    "篮球从贴手到持续分离的直接检测链确认了离手区间。"
                    if action["release_recovery"]["source"] == "dense_hand_linked_direct_separation"
                    else "连续三帧自由飞行球与手腕分离，并可反推到最后接触区间。"
                ),
            )
        if action.get("status") == "AVAILABLE" and release_fusion.get("status") != "ok":
            action.update(
                release_event_status="UNVERIFIED_FALLBACK",
                reason="这段视频还没可靠确认球在哪一帧离手；动作先后诊断已暂停，避免把识别误差说成投篮问题。",
                phases=[],
            )
            coordination = action.get("coordination_v2")
            if isinstance(coordination, dict):
                coordination.update(
                    status="PARTIAL_EVIDENCE",
                    reason="离手时刻证据不足，暂不输出整体动作结论。",
                    primary_issue={
                        "code": "release_event_unverified",
                        "title": "没有可靠确认球离手时刻",
                        "detail": "系统暂停动作先后诊断，避免把识别误差当成投篮问题。",
                    },
                )
        if action.get("status") == "AVAILABLE":
            try:
                action["camera_motion"] = assess_camera_motion(temp_path, meta, action, dense_ball_observations)
            except cv2.error:
                action["camera_motion"] = {"status": "UNKNOWN", "basis": "background_feature_motion"}
        response["ball_track_evidence"] = ball_track_evidence.to_dict()
        if ratio_fallback and not advanced_eye_applied and not action.get("release_recovery"):
            risk_flags = list(release_fusion.get("risk_flags") or [])
            if "fallback_release_unverified" not in risk_flags:
                risk_flags.append("fallback_release_unverified")
            release_fusion.update(
                status="insufficient_data",
                final_source="fallback_reference_frame",
                evidence_scope="reference_frame_only",
                agreement_level="release_event_unverified",
                reason="按固定时间选出的画面不能确认球何时离手；这些画面只用于回看身体动作和可能的篮球位置。",
                risk_flags=risk_flags,
            )
        response["release_fusion"] = release_fusion
        release_measurement = release_fusion_to_measurement(
            release_fusion,
            ball_track_evidence
            if not ratio_fallback and not (
                p_eye_epoch and p_eye_epoch[0] < p_eye_epoch[1]
            )
            else None,
        )
        response["release_measurement"] = publish_release_measurement(
            release_measurement, timing_quality, p_eye_epoch,
        )
        response["ball_trajectory_quality"] = gate_trajectory_for_no_shot(
            assess_ball_trajectory_quality(
                dense_ball_observations, action, release_measurement,
            ),
            action,
        )
        if ratio_fallback and not action.get("release_recovery"):
            response["ball_trajectory_quality"].update(
                flight_trajectory_ready=False,
                reason="还没看清球在哪一帧离手；零散的篮球位置可以回看，但不会连成本次投篮的球路。",
            )
        dense_payload = add_measurement_membership(
            dense_ball_observations,
            release_measurement,
        ).to_dict()
        response["dense_ball_observations"] = publish_analysis_frame_images(
            dense_payload, source_sha256,
        )
        eye_result = publish_p_eye_contract(response.get("p_eye"))
        response["p_eye"] = eye_result
        provenance = response["analysis_provenance"]
        provenance["research_eye_status"] = (
            eye_result.get("execution_status") if eye_result else "NOT_RUN"
        )
        provenance["research_eye_status_semantics"] = "execution_result_legacy"
        provenance["research_eye_execution_status"] = (
            eye_result.get("execution_status") if eye_result else "NOT_RUN"
        )
        provenance["research_eye_evidence_status"] = (
            eye_result.get("evidence_status") if eye_result else "NOT_RUN"
        )
        provenance["research_eye_publishable"] = bool(
            eye_result and eye_result.get("publishable")
        )
        return response
    finally:
        await cleanup_uploaded_video(file, temp_path)


@app.post("/api/analyze-running")
async def analyze_running_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    temp_path: Path | None = None
    try:
        temp_path, source_sha256 = await save_uploaded_video(
            file,
            "run.mp4",
            "视频超过 250 MB，请裁成 6–20 秒后再上传",
        )
        meta = video_metadata(temp_path)
        if meta["duration"] < 1.5:
            raise HTTPException(status_code=400, detail="视频太短，请上传至少 4 个连续步态周期")
        result = analyze_running_video(temp_path, meta)
        return {
            "analysis_type": "single_running_clip",
            "analysis_version": "p-run-2d-gait-2026-09-28.15",
            "source_sha256": source_sha256,
            "metadata": meta,
            "running_analysis": result,
            "provenance": {
                "pose_model": POSE_MODEL_PATH.name,
                "analysis_pose_model": POSE_MODEL_PATH.name,
                "display_pose_model": "RTMPose-m Body7",
                "contact_method": "forward-reach-extension-peaks-v3",
                "scope": "single-person-side-view-2d",
            },
        }
    finally:
        await cleanup_uploaded_video(file, temp_path)


@app.post("/api/analyze-squat")
async def analyze_squat_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    temp_path: Path | None = None
    try:
        temp_path, source_sha256 = await save_uploaded_video(
            file,
            "squat.mp4",
            "视频超过 250 MB，请裁成 5–30 秒后再上传",
        )
        meta = video_metadata(temp_path)
        if meta["duration"] < 2:
            raise HTTPException(status_code=400, detail="视频太短，请至少拍清一次完整下蹲和站起")
        result = analyze_squat_video(temp_path, meta)
        return {
            "analysis_type": "single_squat_set",
            "analysis_version": "p-squat-2d-2026-09-28.4",
            "source_sha256": source_sha256,
            "metadata": meta,
            "squat_analysis": result,
            "provenance": {
                "pose_model": POSE_MODEL_PATH.name,
                "analysis_pose_model": POSE_MODEL_PATH.name,
                "display_pose_model": "RTMPose-m Body7",
                "rep_method": "adaptive-knee-cycle-v1",
                "scope": "single-person-side-view-2d",
            },
        }
    finally:
        await cleanup_uploaded_video(file, temp_path)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_ROOT / "home.html")


@app.get("/basketball")
def basketball_page() -> FileResponse:
    return FileResponse(STATIC_ROOT / "index.html")


@app.get("/running")
def running_page() -> FileResponse:
    return FileResponse(STATIC_ROOT / "running.html")


@app.get("/squat")
def squat_page() -> FileResponse:
    return FileResponse(STATIC_ROOT / "squat.html")


@app.get("/api/analysis-media/{analysis_id}/frame/{frame_index}.jpg")
def analysis_frame_image(analysis_id: str, frame_index: int) -> Response:
    with analysis_media_lock:
        item = analysis_media_cache.get(analysis_id)
        if not item or time.time() - float(item["created_at"]) > ANALYSIS_MEDIA_TTL_SECONDS:
            analysis_media_cache.pop(analysis_id, None)
            raise HTTPException(status_code=404, detail="证据画面已过期，请重新分析后再查看")
        jpeg = item["frames"].get(frame_index)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="未找到这张证据画面，请重新分析后再查看")
        analysis_media_cache.move_to_end(analysis_id)
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": f"private, max-age={ANALYSIS_MEDIA_TTL_SECONDS}"},
    )


app.mount("/next", StaticFiles(directory=ROOT / "shot-analyzer-next", html=True), name="next")
app.mount("/", StaticFiles(directory=STATIC_ROOT), name="static")
