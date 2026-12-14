from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CONTRACT_VERSION = "P-EYE-GEO-PIXEL-V0.1"


@dataclass(frozen=True)
class GeoConfig:
    roi_scale: float = 2.0
    min_roi_half_size_px: int = 24
    radial_angle_count: int = 96
    radial_rmin_scale: float = 0.28
    radial_rmax_scale: float = 0.82
    method_center_agreement_scale: float = 0.18
    method_diameter_agreement_scale: float = 0.18
    max_center_shift_scale: float = 0.24
    radial_max_median_residual_scale: float = 0.085
    diameter_min_prior_scale: float = 0.60
    diameter_max_prior_scale: float = 1.35
    color_max_axis_ratio: float = 1.55
    strong_radial_residual_scale: float = 0.045
    strong_radial_center_shift_scale: float = 0.12
    low_pixel_diameter_px: float = 14.0


def _bbox_short_side(bbox: list[float] | tuple[float, ...]) -> float | None:
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = map(float, bbox)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    return min(w, h)


def detector_scale_prior(x1_row: dict[str, Any], fallback: float | None) -> dict[str, Any]:
    vals = []
    for ev in x1_row.get("evidence", []) or []:
        bbox = ev.get("bbox_xyxy")
        if bbox is None:
            continue
        d = _bbox_short_side(bbox)
        if d is not None and math.isfinite(d):
            vals.append(float(d))
    if vals:
        arr = np.asarray(vals, dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        return {
            "status": "AVAILABLE",
            "median_short_side_px": med,
            "mad_short_side_px": mad,
            "sample_count": len(vals),
            "role": "ROI_SEARCH_SCALE_ONLY_NOT_METRIC_MEASUREMENT",
        }
    if fallback is not None and math.isfinite(float(fallback)) and float(fallback) > 0:
        return {
            "status": "FALLBACK_FUSED_TRACK_SCALE",
            "median_short_side_px": float(fallback),
            "mad_short_side_px": None,
            "sample_count": 0,
            "role": "ROI_SEARCH_SCALE_ONLY_NOT_METRIC_MEASUREMENT",
        }
    return {
        "status": "UNAVAILABLE",
        "median_short_side_px": None,
        "mad_short_side_px": None,
        "sample_count": 0,
        "role": "ROI_SEARCH_SCALE_ONLY_NOT_METRIC_MEASUREMENT",
    }


def _radial_edge_estimator(frame: np.ndarray, cx: float, cy: float, scale: float, cfg: GeoConfig) -> dict[str, Any]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    h, w = gray.shape
    rmin = max(3.5, cfg.radial_rmin_scale * scale)
    rmax = max(rmin + 3.0, cfg.radial_rmax_scale * scale)
    points, strengths = [], []
    for theta in np.linspace(0.0, 2.0 * math.pi, cfg.radial_angle_count, endpoint=False):
        sample_count = max(16, int(math.ceil((rmax - rmin) * 4.0)) + 1)
        rs = np.linspace(rmin, rmax, sample_count)
        xs = cx + rs * math.cos(theta)
        ys = cy + rs * math.sin(theta)
        xi = np.clip(np.rint(xs).astype(int), 0, w - 1)
        yi = np.clip(np.rint(ys).astype(int), 0, h - 1)
        radial_grad = gx[yi, xi] * math.cos(theta) + gy[yi, xi] * math.sin(theta)
        strength = np.abs(radial_grad)
        j = int(np.argmax(strength))
        points.append((float(xs[j]), float(ys[j])))
        strengths.append(float(strength[j]))

    pts = np.asarray(points, dtype=np.float64)
    weights = np.asarray(strengths, dtype=np.float64)
    if len(pts) < 10:
        return {"status": "UNAVAILABLE", "reason": "INSUFFICIENT_RADIAL_POINTS"}
    weights = weights / max(float(np.max(weights)), 1e-9)
    mask = np.ones(len(pts), dtype=bool)
    fitted = None
    residuals = None
    for _ in range(5):
        q = pts[mask]
        ww = weights[mask]
        if len(q) < 10:
            break
        A = np.column_stack((q[:, 0], q[:, 1], np.ones(len(q))))
        b = -(q[:, 0] ** 2 + q[:, 1] ** 2)
        sw = np.sqrt(np.clip(ww, 1e-3, None))
        coef, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
        aa, bb, cc = coef
        fx, fy = -aa / 2.0, -bb / 2.0
        radius2 = fx * fx + fy * fy - cc
        if radius2 <= 0:
            break
        radius = math.sqrt(radius2)
        residuals = np.abs(np.hypot(pts[:, 0] - fx, pts[:, 1] - fy) - radius)
        med = float(np.median(residuals[mask]))
        mad = float(np.median(np.abs(residuals[mask] - med))) + 1e-6
        new_mask = residuals <= max(1.2, med + 2.5 * 1.4826 * mad)
        fitted = (float(fx), float(fy), float(radius))
        if int(new_mask.sum()) < 10 or np.array_equal(new_mask, mask):
            mask = new_mask if int(new_mask.sum()) >= 10 else mask
            break
        mask = new_mask

    if fitted is None or residuals is None:
        return {"status": "UNAVAILABLE", "reason": "CIRCLE_FIT_FAILED"}
    fx, fy, radius = fitted
    inlier_res = residuals[mask]
    return {
        "status": "AVAILABLE",
        "center_x_px": fx,
        "center_y_px": fy,
        "diameter_px": 2.0 * radius,
        "median_residual_px": float(np.median(inlier_res)),
        "p90_residual_px": float(np.percentile(inlier_res, 90)),
        "inlier_count": int(mask.sum()),
        "ray_count": int(len(pts)),
        "median_boundary_gradient": float(np.median(weights[mask])) if int(mask.sum()) else None,
    }


def _adaptive_color_ellipse(frame: np.ndarray, cx: float, cy: float, scale: float, cfg: GeoConfig) -> dict[str, Any]:
    h, w = frame.shape[:2]
    R = int(max(cfg.min_roi_half_size_px, math.ceil(cfg.roi_scale * scale)))
    x0, x1 = max(0, int(round(cx)) - R), min(w, int(round(cx)) + R + 1)
    y0, y1 = max(0, int(round(cy)) - R), min(h, int(round(cy)) + R + 1)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return {"status": "UNAVAILABLE", "reason": "EMPTY_ROI"}
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.indices(crop.shape[:2])
    lx, ly = cx - x0, cy - y0
    rr = np.hypot(xx - lx, yy - ly)
    fg_mask = rr <= max(2.0, 0.22 * scale)
    bg_mask = (rr >= 0.75 * scale) & (rr <= 1.35 * scale)
    if int(fg_mask.sum()) < 5 or int(bg_mask.sum()) < 20:
        return {"status": "UNAVAILABLE", "reason": "INSUFFICIENT_COLOR_SAMPLES"}
    fg, bg = lab[fg_mask], lab[bg_mask]
    fmu, bmu = np.median(fg, axis=0), np.median(bg, axis=0)
    both = np.vstack((fg, bg))
    med = np.median(both, axis=0)
    channel_scale = np.median(np.abs(both - med), axis=0) * 1.4826
    channel_scale = np.maximum(channel_scale, np.asarray([6.0, 4.0, 4.0], dtype=np.float32))
    df = np.sum(((lab - fmu) / channel_scale) ** 2, axis=2)
    db = np.sum(((lab - bmu) / channel_scale) ** 2, axis=2)
    mask = ((df < db * 0.82) & (rr <= 0.90 * scale)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(mask, (rr <= 0.18 * scale).astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return {"status": "UNAVAILABLE", "reason": "NO_FOREGROUND_COMPONENT"}
    sx, sy = int(round(lx)), int(round(ly))
    sx = int(np.clip(sx, 0, labels.shape[1] - 1))
    sy = int(np.clip(sy, 0, labels.shape[0] - 1))
    label = int(labels[sy, sx])
    if label == 0:
        label = min(range(1, n), key=lambda j: (centroids[j][0] - lx) ** 2 + (centroids[j][1] - ly) ** 2)
    component = (labels == label).astype(np.uint8) * 255
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"status": "UNAVAILABLE", "reason": "NO_COMPONENT_CONTOUR"}
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if len(contour) < 5 or area < 10.0:
        return {"status": "UNAVAILABLE", "reason": "CONTOUR_TOO_SMALL"}
    (ex, ey), (a, b), angle = cv2.fitEllipse(contour)
    major, minor = max(float(a), float(b)), min(float(a), float(b))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gmag = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    pts = contour[:, 0, :]
    edge_strength = float(np.median(gmag[pts[:, 1], pts[:, 0]])) if len(pts) else 0.0
    return {
        "status": "AVAILABLE",
        "center_x_px": float(x0 + ex),
        "center_y_px": float(y0 + ey),
        "minor_axis_px": minor,
        "major_axis_px": major,
        "axis_ratio": major / max(minor, 1e-6),
        "area_px2": area,
        "median_contour_gradient": edge_strength,
    }


def measure_frame(frame: np.ndarray, x4_row: dict[str, Any], x1_row: dict[str, Any], cfg: GeoConfig) -> dict[str, Any]:
    cx = float(x4_row["center_x_px"])
    cy = float(x4_row["center_y_px"])
    prior = detector_scale_prior(x1_row, x4_row.get("apparent_short_side_px"))
    scale = prior.get("median_short_side_px")
    if scale is None or not math.isfinite(float(scale)) or float(scale) <= 0:
        return {"status": "UNAVAILABLE", "reason": "NO_ROI_SCALE_PRIOR"}
    scale = float(scale)
    radial = _radial_edge_estimator(frame, cx, cy, scale, cfg)
    color = _adaptive_color_ellipse(frame, cx, cy, scale, cfg)

    flags: list[str] = []
    if scale < cfg.low_pixel_diameter_px:
        flags.append("LOW_PIXEL_SIZE")

    def radial_ok() -> bool:
        if radial.get("status") != "AVAILABLE":
            return False
        shift = math.hypot(radial["center_x_px"] - cx, radial["center_y_px"] - cy)
        d = float(radial["diameter_px"])
        residual = float(radial["median_residual_px"])
        return (
            shift <= cfg.max_center_shift_scale * scale
            and cfg.diameter_min_prior_scale * scale <= d <= cfg.diameter_max_prior_scale * scale
            and residual <= max(0.8, cfg.radial_max_median_residual_scale * scale)
        )

    def color_ok() -> bool:
        if color.get("status") != "AVAILABLE":
            return False
        shift = math.hypot(color["center_x_px"] - cx, color["center_y_px"] - cy)
        d = float(color["minor_axis_px"])
        ratio = float(color["axis_ratio"])
        return (
            shift <= cfg.max_center_shift_scale * scale
            and cfg.diameter_min_prior_scale * scale <= d <= cfg.diameter_max_prior_scale * scale
            and ratio <= cfg.color_max_axis_ratio
        )

    rok, cok = radial_ok(), color_ok()
    center_candidates = []
    if rok:
        center_candidates.append(("RADIAL_EDGE", float(radial["center_x_px"]), float(radial["center_y_px"])))
    if cok:
        center_candidates.append(("ADAPTIVE_COLOR_ELLIPSE", float(color["center_x_px"]), float(color["center_y_px"])))

    radial_strong = False
    if rok:
        radial_shift = math.hypot(radial["center_x_px"] - cx, radial["center_y_px"] - cy)
        radial_strong = (
            radial_shift <= cfg.strong_radial_center_shift_scale * scale
            and float(radial["median_residual_px"]) <= max(0.55, cfg.strong_radial_residual_scale * scale)
            and int(radial.get("inlier_count", 0)) >= int(0.75 * cfg.radial_angle_count)
        )

    center_status = "UNAVAILABLE"
    center_x = center_y = center_unc = None
    center_method = None
    method_center_disagreement = None
    if rok and cok:
        ax, ay = float(radial["center_x_px"]), float(radial["center_y_px"])
        bx, by = float(color["center_x_px"]), float(color["center_y_px"])
        method_center_disagreement = math.hypot(ax - bx, ay - by)
        if method_center_disagreement <= cfg.method_center_agreement_scale * scale:
            center_x, center_y = (ax + bx) / 2.0, (ay + by) / 2.0
            center_unc = max(0.35, method_center_disagreement / 2.0)
            center_status = "AVAILABLE"
            center_method = "PIXEL_METHOD_FUSION"
        elif radial_strong:
            center_x, center_y = ax, ay
            center_unc = max(0.6, float(radial["median_residual_px"]))
            center_status = "AVAILABLE"
            center_method = "STRONG_RADIAL_EDGE"
            flags.append("COLOR_CENTER_REJECTED")
        else:
            flags.append("CENTER_METHOD_DISAGREEMENT")
    elif rok and radial_strong:
        center_x, center_y = float(radial["center_x_px"]), float(radial["center_y_px"])
        center_unc = max(0.6, float(radial["median_residual_px"]))
        center_status = "AVAILABLE"
        center_method = "STRONG_RADIAL_EDGE"
        flags.append("SINGLE_PIXEL_CENTER_METHOD")
    elif cok:
        # Color-only center can be useful as supporting evidence, but V0.1 does not
        # promote it to measurement-grade center without edge corroboration.
        flags.append("COLOR_ONLY_CENTER_WITHHELD")
    elif rok:
        flags.append("WEAK_RADIAL_CENTER_WITHHELD")

    diameter_status = "UNAVAILABLE"
    diameter = diameter_unc = major_axis = axis_ratio = None
    diameter_method = None
    if rok and cok and method_center_disagreement is not None and method_center_disagreement <= cfg.method_center_agreement_scale * scale:
        dr = float(radial["diameter_px"])
        dc = float(color["minor_axis_px"])
        diff = abs(dr - dc)
        if diff <= cfg.method_diameter_agreement_scale * scale:
            diameter = (dr + dc) / 2.0
            diameter_unc = max(0.6, diff / 2.0, float(radial["median_residual_px"]))
            major_axis = float(color["major_axis_px"])
            axis_ratio = float(color["axis_ratio"])
            diameter_status = "AVAILABLE"
            diameter_method = "RADIAL_EDGE_PLUS_COLOR_MINOR_AXIS"
        elif radial_strong:
            diameter = dr
            diameter_unc = max(1.0, 1.5 * float(radial["median_residual_px"]))
            diameter_status = "AVAILABLE"
            diameter_method = "STRONG_RADIAL_EDGE_ONLY"
            flags.append("COLOR_DIAMETER_REJECTED")
        else:
            flags.append("DIAMETER_METHOD_DISAGREEMENT")
    elif radial_strong:
        diameter = float(radial["diameter_px"])
        diameter_unc = max(1.0, 1.5 * float(radial["median_residual_px"]))
        diameter_status = "AVAILABLE"
        diameter_method = "STRONG_RADIAL_EDGE_ONLY"
        flags.append("SINGLE_PIXEL_DIAMETER_METHOD")
    else:
        # Deliberately do not publish a color-only diameter in V0.1: local color
        # segmentation can under-segment a partially blended/blurred basketball.
        if cok:
            flags.append("COLOR_ONLY_DIAMETER_WITHHELD")
        flags.append("PIXEL_BOUNDARY_UNQUALIFIED")

    if axis_ratio is not None and axis_ratio >= 1.25:
        flags.append("ELONGATION_OR_MOTION_BLUR_SUSPECTED")

    status = "AVAILABLE" if center_status == "AVAILABLE" else "UNAVAILABLE"
    if center_status == "AVAILABLE" and diameter_status != "AVAILABLE":
        status = "CENTER_ONLY"

    return {
        "status": status,
        "frame_index": int(x4_row["frame_index"]),
        "timestamp": float(x4_row.get("timestamp", 0.0)),
        "identity": {
            "observation_id": x4_row.get("observation_id"),
            "observation_type": x4_row.get("observation_type"),
            "selection_origin": x4_row.get("selection_origin"),
            "x4_center_px": [cx, cy],
        },
        "detector_scale_prior": prior,
        "center": {
            "status": center_status,
            "x_px": center_x,
            "y_px": center_y,
            "uncertainty_px_1sigma_proxy": center_unc,
            "method": center_method,
        },
        "apparent_geometry": {
            "diameter_status": diameter_status,
            "minor_axis_px": diameter,
            "minor_axis_uncertainty_px_1sigma_proxy": diameter_unc,
            "major_axis_px": major_axis,
            "axis_ratio": axis_ratio,
            "method": diameter_method,
            "metric_role": "IMAGE_SPACE_ONLY_NO_METRIC_DEPTH_YET",
        },
        "pixel_estimators": {"radial_edge": radial, "adaptive_color_ellipse": color},
        "quality_flags": sorted(set(flags)),
    }


def run_geo_v0(source_video: Path, x1: dict[str, Any], x4: dict[str, Any], cfg: GeoConfig | None = None) -> dict[str, Any]:
    cfg = cfg or GeoConfig()
    if x1.get("benchmark_id") != x4.get("benchmark_id"):
        raise RuntimeError("X1/X4 benchmark mismatch")
    if x1.get("source_video_sha256") != x4.get("source_video_sha256"):
        raise RuntimeError("X1/X4 source hash mismatch")

    trusted = x4.get("trusted_flight_x4") or {}
    if trusted.get("status") != "AVAILABLE":
        raise RuntimeError("X4 TrustedFlight is unavailable; GEO V0 must abstain")
    requested_frames = [int(v) for v in trusted.get("frames", [])]
    if not requested_frames:
        start, end = trusted.get("start_frame"), trusted.get("end_frame")
        if start is None or end is None:
            raise RuntimeError("X4 TrustedFlight has no frame inventory")
        requested_frames = list(range(int(start), int(end) + 1))

    x1_track = {int(r["frame_index"]): r for r in x1.get("track", [])}
    x4_track = {int(r["frame_index"]): r for r in x4.get("track", [])}

    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open source video: {source_video}")
    needed = set(requested_frames)
    decoded: dict[int, np.ndarray] = {}
    idx = 0
    while needed:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in needed:
            decoded[idx] = frame
            needed.remove(idx)
        idx += 1
    cap.release()
    if needed:
        raise RuntimeError(f"Could not decode requested TrustedFlight frames: {sorted(needed)}")

    measurements = []
    for frame_idx in requested_frames:
        x4_row = x4_track.get(frame_idx)
        x1_row = x1_track.get(frame_idx)
        if x4_row is None or x1_row is None:
            measurements.append({"frame_index": frame_idx, "status": "UNAVAILABLE", "reason": "TRACK_ROW_MISSING"})
            continue
        if not str(x4_row.get("observation_type", "")).startswith("OBSERVED"):
            measurements.append({"frame_index": frame_idx, "status": "UNAVAILABLE", "reason": "NON_DIRECT_X4_OBSERVATION"})
            continue
        measurements.append(measure_frame(decoded[frame_idx], x4_row, x1_row, cfg))

    center_ok = [m for m in measurements if (m.get("center") or {}).get("status") == "AVAILABLE"]
    diameter_ok = [m for m in measurements if (m.get("apparent_geometry") or {}).get("diameter_status") == "AVAILABLE"]
    diameters = np.asarray([(m["apparent_geometry"] or {})["minor_axis_px"] for m in diameter_ok], dtype=float) if diameter_ok else np.asarray([])
    if len(diameters):
        med = float(np.median(diameters))
        mad = float(np.median(np.abs(diameters - med)))
    else:
        med = mad = None

    return {
        "contract_version": CONTRACT_VERSION,
        "benchmark_id": x4.get("benchmark_id"),
        "source_video": str(source_video),
        "source_video_sha256": x4.get("source_video_sha256"),
        "method": {
            "name": "P-EYE-GEO V0.1 original-pixel ROI center/minor-axis refinement",
            "identity_source": "P-EYE X4.7 TrustedFlight direct observations only",
            "fused_bbox_role": "ROI/search initialization only; never accepted directly as metric diameter",
            "center_estimators": ["radial edge circle", "adaptive local-color ellipse"],
            "diameter_policy": "minor-axis / radial boundary with method agreement and abstention",
            "metric_calibration_included": False,
            "config": asdict(cfg),
        },
        "trusted_flight_frames": requested_frames,
        "measurements": measurements,
        "summary": {
            "requested_direct_frames": len(requested_frames),
            "center_available_frames": len(center_ok),
            "diameter_available_frames": len(diameter_ok),
            "center_availability_rate": len(center_ok) / max(len(requested_frames), 1),
            "diameter_availability_rate": len(diameter_ok) / max(len(requested_frames), 1),
            "reference_apparent_minor_axis_px_median": med,
            "reference_apparent_minor_axis_px_mad": mad,
            "metric_values_available": False,
            "next_required_stage": "camera/hoop/court geometry plus temporal physical fit and uncertainty propagation",
        },
    }
