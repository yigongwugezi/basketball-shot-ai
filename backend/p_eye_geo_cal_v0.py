from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import cv2
import numpy as np

try:
    from scipy.optimize import least_squares
except Exception as exc:  # pragma: no cover
    least_squares = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None

CONTRACT_VERSION = "P-EYE-GEO-CAL-V0.2"


@dataclass(frozen=True)
class CalConfig:
    principal_point_mode: str = "IMAGE_CENTER_FIXED"
    zero_skew: bool = True
    square_pixels: bool = True
    distortion_model: str = "ZERO_DISTORTION_V0"
    focal_min_width_scale: float = 0.25
    focal_max_width_scale: float = 4.0
    anchor_sigma_px: float = 1.5
    max_board_reprojection_rmse_px: float = 2.5
    max_center_fit_rmse_px: float = 1.5
    max_ball_diameter_normalized_rmse: float = 2.5
    min_metric_center_points: int = 7
    monte_carlo_samples: int = 80
    gravity_mps2: float = 9.80665
    # FIBA 2024 equipment nominal / tolerance envelopes.
    board_width_m_min: float = 1.800
    board_width_m_max: float = 1.830
    board_height_m_min: float = 1.050
    board_height_m_max: float = 1.070
    inner_width_m_min: float = 0.590
    inner_width_m_max: float = 0.610
    inner_height_m_min: float = 0.450
    inner_height_m_max: float = 0.458
    inner_bottom_offset_m_nominal: float = 0.150
    size7_circumference_m_min: float = 0.750
    size7_circumference_m_max: float = 0.770


def _require_scipy() -> None:
    if least_squares is None:
        raise RuntimeError(f"scipy.optimize.least_squares unavailable: {_SCIPY_IMPORT_ERROR}")


def board_object_points(
    board_width_m: float,
    board_height_m: float,
    inner_width_m: float,
    inner_height_m: float,
    inner_bottom_offset_m: float,
) -> np.ndarray:
    """Return TL,TR,BR,BL outer then TL,TR,BR,BL inner in board coordinates.

    Coordinates: X horizontal across the board, Y normal to board plane, Z upward.
    Board bottom center is (0,0,0).
    """
    bw, bh = float(board_width_m), float(board_height_m)
    iw, ih = float(inner_width_m), float(inner_height_m)
    z0 = float(inner_bottom_offset_m)
    return np.asarray([
        [-bw/2, 0.0, bh], [bw/2, 0.0, bh], [bw/2, 0.0, 0.0], [-bw/2, 0.0, 0.0],
        [-iw/2, 0.0, z0+ih], [iw/2, 0.0, z0+ih], [iw/2, 0.0, z0], [-iw/2, 0.0, z0],
    ], dtype=np.float64)


def _project_points(obj: np.ndarray, f: float, cx: float, cy: float, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    K = np.asarray([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    p, _ = cv2.projectPoints(obj, rvec.reshape(3,1), tvec.reshape(3,1), K, None)
    return p[:, 0, :]


def calibrate_board(
    image_points: np.ndarray,
    image_width: int,
    image_height: int,
    object_points: np.ndarray,
    cfg: CalConfig,
) -> dict[str, Any]:
    _require_scipy()
    img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    obj = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    if len(img) != len(obj) or len(img) < 4:
        raise ValueError("image/object anchor count mismatch")
    cx, cy = image_width / 2.0, image_height / 2.0
    fmin = cfg.focal_min_width_scale * image_width
    fmax = cfg.focal_max_width_scale * image_width

    # Initial pose from a set of focal seeds; then jointly refine log(f), rvec, tvec.
    best = None
    for f0 in np.geomspace(max(fmin, 80.0), fmax, 18):
        K0 = np.asarray([[f0,0,cx],[0,f0,cy],[0,0,1]], dtype=np.float64)
        try:
            ok, rv, tv = cv2.solvePnP(obj, img, K0, None, flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            continue
        if not ok:
            continue
        theta0 = np.r_[math.log(f0), rv.ravel(), tv.ravel()]

        def residual(theta: np.ndarray) -> np.ndarray:
            f = float(math.exp(theta[0]))
            if not (fmin <= f <= fmax):
                # smooth penalty outside plausible envelope
                pen = 10.0 * (math.log(max(f, 1e-9)) - math.log(np.clip(f, fmin, fmax)))
            else:
                pen = 0.0
            pred = _project_points(obj, f, cx, cy, theta[1:4], theta[4:7])
            rr = (pred - img).ravel()
            return np.r_[rr, pen]

        sol = least_squares(residual, theta0, loss="soft_l1", f_scale=1.0, max_nfev=5000)
        f = float(math.exp(sol.x[0]))
        pred = _project_points(obj, f, cx, cy, sol.x[1:4], sol.x[4:7])
        errors = np.linalg.norm(pred - img, axis=1)
        rmse = float(np.sqrt(np.mean(errors**2)))
        R, _ = cv2.Rodrigues(sol.x[1:4].reshape(3,1))
        zc = (R @ obj.T + sol.x[4:7].reshape(3,1))[2]
        cheirality = bool(np.all(zc > 0))
        cand = (rmse if cheirality else rmse + 1e3, f, sol, pred, errors, R)
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        return {"status":"UNAVAILABLE","reason":"BOARD_CALIBRATION_FAILED"}
    _, f, sol, pred, errors, R = best
    rv, tv = sol.x[1:4], sol.x[4:7]
    K = np.asarray([[f,0,cx],[0,f,cy],[0,0,1]], dtype=np.float64)
    camera_center = (-R.T @ tv.reshape(3,1)).ravel()
    hfov = math.degrees(2.0 * math.atan(image_width / (2.0*f)))
    return {
        "status":"AVAILABLE",
        "focal_length_px":f,
        "principal_point_px":[cx,cy],
        "horizontal_fov_deg":hfov,
        "rotation_matrix_world_to_camera":R.tolist(),
        "rvec":rv.tolist(),
        "tvec_m":tv.tolist(),
        "camera_center_board_world_m":camera_center.tolist(),
        "reprojection_rmse_px":float(np.sqrt(np.mean(errors**2))),
        "reprojection_errors_px":errors.tolist(),
        "reprojected_anchor_points_px":pred.tolist(),
        "intrinsics":K.tolist(),
    }


def _project_world(pw: np.ndarray, calibration: dict[str, Any]) -> tuple[np.ndarray, float]:
    K = np.asarray(calibration["intrinsics"], dtype=np.float64)
    R = np.asarray(calibration["rotation_matrix_world_to_camera"], dtype=np.float64)
    t = np.asarray(calibration["tvec_m"], dtype=np.float64).reshape(3,1)
    pc = R @ np.asarray(pw, dtype=np.float64).reshape(3,1) + t
    x,y,z = pc.ravel()
    if z <= 1e-6:
        return np.asarray([np.nan,np.nan]), float(z)
    uv = np.asarray([K[0,0]*x/z + K[0,2], K[1,1]*y/z + K[1,2]])
    return uv, float(z)


def fit_ballistic_trajectory(
    geo: dict[str, Any],
    strict_release_frame: int,
    fps: float,
    calibration: dict[str, Any],
    cfg: CalConfig,
) -> dict[str, Any]:
    _require_scipy()
    centers = []
    for m in geo.get("measurements", []):
        c = m.get("center") or {}
        if c.get("status") != "AVAILABLE":
            continue
        sig = float(c.get("uncertainty_px_1sigma_proxy") or 1.0)
        centers.append((int(m["frame_index"]), float(c["x_px"]), float(c["y_px"]), max(sig,0.5)))
    if len(centers) < cfg.min_metric_center_points:
        return {"status":"UNAVAILABLE","reason":"INSUFFICIENT_GEO_CENTERS","point_count":len(centers)}

    K = np.asarray(calibration["intrinsics"], dtype=np.float64)
    R = np.asarray(calibration["rotation_matrix_world_to_camera"], dtype=np.float64)
    tvec = np.asarray(calibration["tvec_m"], dtype=np.float64).reshape(3,1)
    f, cx, cy = K[0,0], K[0,2], K[1,2]
    # Seed first world point with a conservative camera depth near the board depth.
    fi0,u0,v0,s0 = centers[0]
    board_origin_cam = tvec.ravel()
    zseed = max(2.0, float(board_origin_cam[2]))
    pc0 = np.asarray([(u0-cx)*zseed/f, (v0-cy)*zseed/f, zseed], dtype=np.float64).reshape(3,1)
    pw0 = (R.T @ (pc0 - tvec)).ravel()
    # generic free-throw-ish seed only initializes optimization; it is not a prior/gate.
    theta0 = np.r_[pw0, 0.0, 6.5, 4.5]
    gvec = np.asarray([0.0,0.0,-cfg.gravity_mps2], dtype=np.float64)

    def residual(theta: np.ndarray) -> np.ndarray:
        p0, vel = theta[:3], theta[3:]
        rr=[]
        for fi,u,v,sig in centers:
            dt=(fi-int(strict_release_frame))/float(fps)
            pw=p0+vel*dt+0.5*gvec*dt*dt
            uv,z=_project_world(pw,calibration)
            if not np.isfinite(uv).all() or z <= 0:
                rr.extend([100.0,100.0])
            else:
                rr.extend(((uv-np.asarray([u,v]))/sig).tolist())
        return np.asarray(rr,dtype=np.float64)

    sol=least_squares(residual,theta0,loss="huber",f_scale=2.0,max_nfev=6000)
    p0,vel=sol.x[:3],sol.x[3:]
    rows=[]; pixel_errors=[]
    for fi,u,v,sig in centers:
        dt=(fi-int(strict_release_frame))/float(fps)
        pw=p0+vel*dt+0.5*gvec*dt*dt
        uv,z=_project_world(pw,calibration)
        err=float(np.linalg.norm(uv-np.asarray([u,v])))
        pixel_errors.append(err)
        rows.append({"frame_index":fi,"dt_s":dt,"observed_center_px":[u,v],"predicted_center_px":uv.tolist(),"reprojection_error_px":err,"world_center_m":pw.tolist(),"camera_depth_m":z})
    horiz=float(math.hypot(vel[0],vel[1]))
    speed=float(np.linalg.norm(vel))
    elev=float(math.degrees(math.atan2(vel[2],max(horiz,1e-9))))
    return {
        "status":"AVAILABLE",
        "release_position_board_world_m":p0.tolist(),
        "release_velocity_board_world_mps":vel.tolist(),
        "release_speed_mps":speed,
        "release_elevation_angle_deg":elev,
        "horizontal_speed_mps":horiz,
        "center_reprojection_rmse_px":float(np.sqrt(np.mean(np.asarray(pixel_errors)**2))),
        "point_count":len(centers),
        "fit_rows":rows,
        "optimizer_cost":float(sol.cost),
        "optimizer_success":bool(sol.success),
    }


def ball_diameter_crosscheck(
    geo: dict[str, Any], trajectory: dict[str, Any], calibration: dict[str, Any], cfg: CalConfig
) -> dict[str, Any]:
    if trajectory.get("status") != "AVAILABLE":
        return {"status":"UNAVAILABLE","reason":"TRAJECTORY_UNAVAILABLE"}
    rows_by_frame={int(r["frame_index"]):r for r in trajectory.get("fit_rows",[])}
    physical_d_nom=((cfg.size7_circumference_m_min+cfg.size7_circumference_m_max)/2.0)/math.pi
    physical_d_half=((cfg.size7_circumference_m_max-cfg.size7_circumference_m_min)/2.0)/math.pi
    f=float(calibration["focal_length_px"])
    vals=[]
    for m in geo.get("measurements",[]):
        ag=m.get("apparent_geometry") or {}
        if ag.get("diameter_status") != "AVAILABLE":
            continue
        row=rows_by_frame.get(int(m["frame_index"]))
        if row is None:
            continue
        z=float(row["camera_depth_m"])
        pred=f*physical_d_nom/z
        obs=float(ag["minor_axis_px"])
        sig_meas=max(float(ag.get("minor_axis_uncertainty_px_1sigma_proxy") or 1.0),0.6)
        sig_phys=f*physical_d_half/max(z,1e-6)
        sig=math.sqrt(sig_meas**2+sig_phys**2)
        vals.append({"frame_index":int(m["frame_index"]),"observed_minor_axis_px":obs,"predicted_size7_diameter_px":pred,"sigma_px":sig,"normalized_residual":(pred-obs)/sig})
    if not vals:
        return {"status":"UNAVAILABLE","reason":"NO_QUALIFIED_GEO_DIAMETERS"}
    nrmse=float(np.sqrt(np.mean([v["normalized_residual"]**2 for v in vals])))
    return {
        "status":"AVAILABLE",
        "assumption":"FIBA_SIZE7_UNVERIFIED",
        "size7_circumference_m_range":[cfg.size7_circumference_m_min,cfg.size7_circumference_m_max],
        "nominal_diameter_m":physical_d_nom,
        "normalized_rmse":nrmse,
        "sample_count":len(vals),
        "rows":vals,
    }


def run_geo_cal_v0(
    anchors: dict[str,Any], manifest: dict[str,Any], x2: dict[str,Any], geo: dict[str,Any], cfg: CalConfig|None=None
) -> dict[str,Any]:
    cfg=cfg or CalConfig()
    if anchors.get("benchmark_id") != manifest.get("benchmark_id"):
        raise RuntimeError("Anchor/manifest benchmark mismatch")
    if geo.get("benchmark_id") != manifest.get("benchmark_id") or x2.get("benchmark_id") != manifest.get("benchmark_id"):
        raise RuntimeError("GEO/X2/manifest benchmark mismatch")
    width,height=int(manifest["width_px"]),int(manifest["height_px"])
    imgpts=np.asarray(anchors["points_px"],dtype=np.float64)
    if imgpts.shape != (8,2):
        raise ValueError("GEO-CAL V0.2 requires 8 points: outer TL/TR/BR/BL then inner TL/TR/BR/BL")
    # Nominal dimensions for the primary solution; tolerances are retained as uncertainty metadata.
    bw=(cfg.board_width_m_min+cfg.board_width_m_max)/2
    bh=(cfg.board_height_m_min+cfg.board_height_m_max)/2
    iw=(cfg.inner_width_m_min+cfg.inner_width_m_max)/2
    ih=(cfg.inner_height_m_min+cfg.inner_height_m_max)/2
    obj=board_object_points(bw,bh,iw,ih,cfg.inner_bottom_offset_m_nominal)
    cal=calibrate_board(imgpts,width,height,obj,cfg)
    strict=((x2.get("human_ball_release") or {}).get("strict_release") or {}).get("frame")
    if strict is None:
        traj={"status":"UNAVAILABLE","reason":"STRICT_RELEASE_UNAVAILABLE"}
    elif cal.get("status") != "AVAILABLE":
        traj={"status":"UNAVAILABLE","reason":"CALIBRATION_UNAVAILABLE"}
    else:
        traj=fit_ballistic_trajectory(geo,int(strict),float(manifest["fps"]),cal,cfg)
    diameter=ball_diameter_crosscheck(geo,traj,cal,cfg) if cal.get("status")=="AVAILABLE" else {"status":"UNAVAILABLE","reason":"CALIBRATION_UNAVAILABLE"}

    reasons=[]
    if cal.get("status")!="AVAILABLE": reasons.append("BOARD_CALIBRATION_UNAVAILABLE")
    elif float(cal["reprojection_rmse_px"])>cfg.max_board_reprojection_rmse_px: reasons.append("BOARD_REPROJECTION_UNSTABLE")
    if traj.get("status")!="AVAILABLE": reasons.append("TRAJECTORY_FIT_UNAVAILABLE")
    elif float(traj["center_reprojection_rmse_px"])>cfg.max_center_fit_rmse_px: reasons.append("BALLISTIC_REPROJECTION_UNSTABLE")
    if diameter.get("status")!="AVAILABLE": reasons.append("BALL_DIAMETER_CROSSCHECK_UNAVAILABLE")
    elif float(diameter["normalized_rmse"])>cfg.max_ball_diameter_normalized_rmse: reasons.append("BALL_DIAMETER_SCALE_INCONSISTENT")
    # Camera calibration is user-clicked and equipment compliance is unverified in V0.2.
    reasons.extend(["HUMAN_CLICKED_CALIBRATION_ANCHORS","STANDARD_EQUIPMENT_DIMENSIONS_UNVERIFIED_ON_SOURCE"])
    metric_qualified = len([r for r in reasons if r not in {"HUMAN_CLICKED_CALIBRATION_ANCHORS","STANDARD_EQUIPMENT_DIMENSIONS_UNVERIFIED_ON_SOURCE"}])==0

    return {
        "contract_version":CONTRACT_VERSION,
        "benchmark_id":manifest.get("benchmark_id"),
        "source_video":manifest.get("source_video"),
        "source_video_sha256":manifest.get("source_video_sha256"),
        "method":{
            "name":"P-EYE-GEO-CAL V0.2 planar backboard calibration + gravity-constrained monocular trajectory audit",
            "calibration_anchor_source":anchors.get("anchor_source","HUMAN_CLICKED"),
            "principal_point":"fixed image center",
            "pixel_aspect_ratio":"1.0 fixed",
            "lens_distortion":"0 fixed in V0.2",
            "equipment_assumption":"FIBA 2024 nominal/tolerance envelope; source compliance unverified",
            "ballistic_model":"constant gravity, no drag/Magnus",
            "config":asdict(cfg),
        },
        "anchors":anchors,
        "calibration":cal,
        "trajectory":traj,
        "ball_diameter_crosscheck":diameter,
        "metric_qualification":{
            "status":"PROVISIONAL_GEOMETRY_PASS" if metric_qualified else "WITHHELD",
            "metric_values_publishable":False,
            "reasons":reasons,
            "policy":"V0.2 estimates are research diagnostics only; ReleaseState remains withheld until automatic/source-verified calibration and uncertainty propagation pass.",
        },
        "summary":{
            "board_reprojection_rmse_px":cal.get("reprojection_rmse_px"),
            "focal_length_px":cal.get("focal_length_px"),
            "trajectory_center_rmse_px":traj.get("center_reprojection_rmse_px"),
            "diagnostic_release_speed_mps":traj.get("release_speed_mps"),
            "diagnostic_release_elevation_angle_deg":traj.get("release_elevation_angle_deg"),
            "diameter_crosscheck_normalized_rmse":diameter.get("normalized_rmse"),
            "metric_qualification_status":"PROVISIONAL_GEOMETRY_PASS" if metric_qualified else "WITHHELD",
            "metric_values_publishable":False,
            "next_required_stage":"source-verified/automatic calibration + Monte-Carlo uncertainty + rim/court consistency before ReleaseState publication",
        },
    }
