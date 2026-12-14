from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from backend.p_eye_geo_cal_v0 import (
    CalConfig,
    ball_diameter_crosscheck,
    board_object_points,
    calibrate_board,
    fit_ballistic_trajectory,
)

CONTRACT_VERSION = "P-EYE-GEO-CAL-V0.3"


@dataclass(frozen=True)
class UncertaintyConfig:
    # Precommitted engineering audit thresholds. They are stability checks, not publication rules.
    samples_per_semantic: int = 64
    random_seed: int = 20260907
    anchor_sigma_px: float = 1.5
    min_success_rate: float = 0.80
    min_board_gate_pass_rate: float = 0.80
    min_trajectory_gate_pass_rate: float = 0.90
    min_diameter_gate_pass_rate: float = 0.70
    max_speed_relative_ci95_width: float = 0.20
    max_angle_ci95_width_deg: float = 5.0
    # FIBA 2024 nominal + one-sided positive tolerance envelopes.
    board_width_nominal_m: float = 1.800
    board_width_max_m: float = 1.830
    board_height_nominal_m: float = 1.050
    board_height_max_m: float = 1.070
    inner_outer_width_nominal_m: float = 0.590
    inner_outer_width_max_m: float = 0.610
    inner_outer_height_nominal_m: float = 0.450
    inner_outer_height_max_m: float = 0.458
    line_width_m: float = 0.050
    inner_bottom_offset_nominal_m: float = 0.150
    inner_bottom_offset_min_m: float = 0.148
    size7_circumference_min_m: float = 0.750
    size7_circumference_max_m: float = 0.770


SEMANTICS = (
    "INNER_OUTSIDE_EDGES",
    "INNER_LINE_CENTER_INTERSECTIONS",
)


def _q(values: list[float], qs=(0.025, 0.5, 0.975)) -> dict[str, float] | None:
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    v = np.quantile(a, qs)
    return {"p2_5": float(v[0]), "median": float(v[1]), "p97_5": float(v[2])}


def _rate(flags: list[bool]) -> float:
    return float(np.mean(np.asarray(flags, dtype=float))) if flags else 0.0


def _sample_dimensions(rng: np.random.Generator, ucfg: UncertaintyConfig, semantic: str) -> dict[str, float]:
    bw = float(rng.uniform(ucfg.board_width_nominal_m, ucfg.board_width_max_m))
    bh = float(rng.uniform(ucfg.board_height_nominal_m, ucfg.board_height_max_m))
    iw_outer = float(rng.uniform(ucfg.inner_outer_width_nominal_m, ucfg.inner_outer_width_max_m))
    ih_outer = float(rng.uniform(ucfg.inner_outer_height_nominal_m, ucfg.inner_outer_height_max_m))
    bottom_outer = float(rng.uniform(ucfg.inner_bottom_offset_min_m, ucfg.inner_bottom_offset_nominal_m))
    if semantic == "INNER_OUTSIDE_EDGES":
        iw, ih, bottom = iw_outer, ih_outer, bottom_outer
    elif semantic == "INNER_LINE_CENTER_INTERSECTIONS":
        # FIBA rectangle dimensions are outside dimensions and line width is 50 mm.
        # A click on the line center intersection therefore spans one line width less.
        iw = iw_outer - ucfg.line_width_m
        ih = ih_outer - ucfg.line_width_m
        bottom = bottom_outer + 0.5 * ucfg.line_width_m
    else:
        raise ValueError(f"Unsupported semantic: {semantic}")
    return {
        "board_width_m": bw,
        "board_height_m": bh,
        "inner_width_m": iw,
        "inner_height_m": ih,
        "inner_bottom_offset_m": bottom,
    }


def run_semantic_ensemble(
    points_px: np.ndarray,
    manifest: dict[str, Any],
    x2: dict[str, Any],
    geo: dict[str, Any],
    semantic: str,
    base_cfg: CalConfig,
    ucfg: UncertaintyConfig,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    width, height = int(manifest["width_px"]), int(manifest["height_px"])
    fps = float(manifest["fps"])
    strict = ((x2.get("human_ball_release") or {}).get("strict_release") or {}).get("frame")
    if strict is None:
        return {"status": "UNAVAILABLE", "reason": "STRICT_RELEASE_UNAVAILABLE", "semantic": semantic}

    records: list[dict[str, Any]] = []
    failures: dict[str, int] = {}
    # V0.3 fixes the nominal-vs-tolerance issue: the ensemble samples the permitted equipment envelope.
    cal_cfg = replace(
        base_cfg,
        board_width_m_min=ucfg.board_width_nominal_m,
        board_width_m_max=ucfg.board_width_max_m,
        board_height_m_min=ucfg.board_height_nominal_m,
        board_height_m_max=ucfg.board_height_max_m,
        inner_width_m_min=ucfg.inner_outer_width_nominal_m,
        inner_width_m_max=ucfg.inner_outer_width_max_m,
        inner_height_m_min=ucfg.inner_outer_height_nominal_m,
        inner_height_m_max=ucfg.inner_outer_height_max_m,
        size7_circumference_m_min=ucfg.size7_circumference_min_m,
        size7_circumference_m_max=ucfg.size7_circumference_max_m,
    )

    for i in range(int(ucfg.samples_per_semantic)):
        jitter = rng.normal(0.0, ucfg.anchor_sigma_px, size=(8, 2))
        sampled_points = np.asarray(points_px, dtype=float) + jitter
        dims = _sample_dimensions(rng, ucfg, semantic)
        obj = board_object_points(
            dims["board_width_m"], dims["board_height_m"], dims["inner_width_m"],
            dims["inner_height_m"], dims["inner_bottom_offset_m"],
        )
        try:
            cal = calibrate_board(sampled_points, width, height, obj, cal_cfg)
            if cal.get("status") != "AVAILABLE":
                failures["CALIBRATION_UNAVAILABLE"] = failures.get("CALIBRATION_UNAVAILABLE", 0) + 1
                continue
            traj = fit_ballistic_trajectory(geo, int(strict), fps, cal, cal_cfg)
            if traj.get("status") != "AVAILABLE":
                failures["TRAJECTORY_UNAVAILABLE"] = failures.get("TRAJECTORY_UNAVAILABLE", 0) + 1
                continue
            diam = ball_diameter_crosscheck(geo, traj, cal, cal_cfg)
            if diam.get("status") != "AVAILABLE":
                failures["DIAMETER_UNAVAILABLE"] = failures.get("DIAMETER_UNAVAILABLE", 0) + 1
                continue
        except Exception as exc:
            key = f"EXCEPTION:{type(exc).__name__}"
            failures[key] = failures.get(key, 0) + 1
            continue
        rec = {
            "sample_index": i,
            "dimensions": dims,
            "focal_length_px": float(cal["focal_length_px"]),
            "board_reprojection_rmse_px": float(cal["reprojection_rmse_px"]),
            "trajectory_center_rmse_px": float(traj["center_reprojection_rmse_px"]),
            "release_speed_mps": float(traj["release_speed_mps"]),
            "release_elevation_angle_deg": float(traj["release_elevation_angle_deg"]),
            "diameter_crosscheck_normalized_rmse": float(diam["normalized_rmse"]),
        }
        rec["board_gate_pass"] = rec["board_reprojection_rmse_px"] <= base_cfg.max_board_reprojection_rmse_px
        rec["trajectory_gate_pass"] = rec["trajectory_center_rmse_px"] <= base_cfg.max_center_fit_rmse_px
        rec["diameter_gate_pass"] = rec["diameter_crosscheck_normalized_rmse"] <= base_cfg.max_ball_diameter_normalized_rmse
        records.append(rec)

    requested = int(ucfg.samples_per_semantic)
    success_rate = len(records) / requested if requested else 0.0
    speed_ci = _q([r["release_speed_mps"] for r in records])
    angle_ci = _q([r["release_elevation_angle_deg"] for r in records])
    focal_ci = _q([r["focal_length_px"] for r in records])
    board_ci = _q([r["board_reprojection_rmse_px"] for r in records])
    traj_ci = _q([r["trajectory_center_rmse_px"] for r in records])
    diam_ci = _q([r["diameter_crosscheck_normalized_rmse"] for r in records])
    speed_rel_width = None
    if speed_ci and speed_ci["median"] > 1e-9:
        speed_rel_width = (speed_ci["p97_5"] - speed_ci["p2_5"]) / speed_ci["median"]
    angle_width = None if not angle_ci else angle_ci["p97_5"] - angle_ci["p2_5"]
    board_rate = _rate([bool(r["board_gate_pass"]) for r in records])
    traj_rate = _rate([bool(r["trajectory_gate_pass"]) for r in records])
    diam_rate = _rate([bool(r["diameter_gate_pass"]) for r in records])

    reasons: list[str] = []
    if success_rate < ucfg.min_success_rate:
        reasons.append("MONTE_CARLO_SUCCESS_RATE_LOW")
    if board_rate < ucfg.min_board_gate_pass_rate:
        reasons.append("BOARD_REPROJECTION_SENSITIVE")
    if traj_rate < ucfg.min_trajectory_gate_pass_rate:
        reasons.append("TRAJECTORY_REPROJECTION_SENSITIVE")
    if diam_rate < ucfg.min_diameter_gate_pass_rate:
        reasons.append("BALL_DIAMETER_SCALE_SENSITIVE")
    if speed_rel_width is None or speed_rel_width > ucfg.max_speed_relative_ci95_width:
        reasons.append("RELEASE_SPEED_UNCERTAINTY_HIGH")
    if angle_width is None or angle_width > ucfg.max_angle_ci95_width_deg:
        reasons.append("RELEASE_ANGLE_UNCERTAINTY_HIGH")

    return {
        "status": "STABILITY_PASS" if not reasons else "STABILITY_WITHHELD",
        "semantic": semantic,
        "requested_samples": requested,
        "successful_samples": len(records),
        "success_rate": success_rate,
        "failure_counts": failures,
        "gate_pass_rates": {
            "board_reprojection": board_rate,
            "trajectory_reprojection": traj_rate,
            "ball_diameter_crosscheck": diam_rate,
        },
        "uncertainty": {
            "focal_length_px_ci95": focal_ci,
            "release_speed_mps_ci95": speed_ci,
            "release_elevation_angle_deg_ci95": angle_ci,
            "board_reprojection_rmse_px_ci95": board_ci,
            "trajectory_center_rmse_px_ci95": traj_ci,
            "diameter_crosscheck_normalized_rmse_ci95": diam_ci,
            "release_speed_relative_ci95_width": speed_rel_width,
            "release_angle_ci95_width_deg": angle_width,
        },
        "stability_reasons": reasons,
        "samples": records,
    }


def run_geo_cal_v0_3(
    anchors: dict[str, Any],
    manifest: dict[str, Any],
    x2: dict[str, Any],
    geo: dict[str, Any],
    base_cfg: CalConfig | None = None,
    ucfg: UncertaintyConfig | None = None,
) -> dict[str, Any]:
    base_cfg = base_cfg or CalConfig()
    ucfg = ucfg or UncertaintyConfig()
    benchmark_id = manifest.get("benchmark_id")
    for name, payload in (("anchors", anchors), ("x2", x2), ("geo", geo)):
        if payload.get("benchmark_id") != benchmark_id:
            raise RuntimeError(f"{name}/manifest benchmark mismatch")
    points = np.asarray(anchors.get("points_px"), dtype=float)
    if points.shape != (8, 2):
        raise ValueError("V0.3 requires the existing 8 clicked seed anchors")

    semantic_runs = []
    for idx, semantic in enumerate(SEMANTICS):
        semantic_runs.append(run_semantic_ensemble(
            points, manifest, x2, geo, semantic, base_cfg, ucfg,
            seed=int(ucfg.random_seed + idx * 100003),
        ))

    med_speed = []
    med_angle = []
    med_focal = []
    for run in semantic_runs:
        u = run.get("uncertainty") or {}
        s = u.get("release_speed_mps_ci95")
        a = u.get("release_elevation_angle_deg_ci95")
        f = u.get("focal_length_px_ci95")
        if s: med_speed.append(float(s["median"]))
        if a: med_angle.append(float(a["median"]))
        if f: med_focal.append(float(f["median"]))
    semantic_speed_spread = max(med_speed) - min(med_speed) if len(med_speed) == 2 else None
    semantic_angle_spread = max(med_angle) - min(med_angle) if len(med_angle) == 2 else None
    semantic_focal_spread = max(med_focal) - min(med_focal) if len(med_focal) == 2 else None

    structural_blockers = [
        "HUMAN_CLICKED_SEED_ANCHORS",
        "INNER_RECTANGLE_ANCHOR_SEMANTICS_AMBIGUOUS",
        "STANDARD_EQUIPMENT_DIMENSIONS_UNVERIFIED_ON_SOURCE",
        "PRINCIPAL_POINT_ASSUMED_IMAGE_CENTER",
        "ZERO_LENS_DISTORTION_ASSUMPTION",
        "SINGLE_PLANAR_VIEW_CALIBRATION",
    ]
    stability_pass = all(r.get("status") == "STABILITY_PASS" for r in semantic_runs)
    # V0.3 deliberately cannot publish metric values. This audit asks whether the diagnostic
    # metric is stable to plausible clicks/equipment tolerances/anchor semantics.
    metric_publishable = False
    return {
        "contract_version": CONTRACT_VERSION,
        "benchmark_id": benchmark_id,
        "source_video": manifest.get("source_video"),
        "source_video_sha256": manifest.get("source_video_sha256"),
        "method": {
            "name": "P-EYE-GEO-CAL V0.3 calibration uncertainty and anchor-semantics audit",
            "input_anchor_source": anchors.get("anchor_source"),
            "semantics_evaluated": list(SEMANTICS),
            "equipment_sampling": "FIBA_2024_nominal_to_positive_tolerance_uniform",
            "anchor_sampling": "iid Gaussian pixel jitter around V0.2 human seed anchors",
            "config": asdict(ucfg),
            "base_calibration_config": asdict(base_cfg),
        },
        "semantic_ensembles": semantic_runs,
        "cross_semantic_sensitivity": {
            "median_release_speed_spread_mps": semantic_speed_spread,
            "median_release_angle_spread_deg": semantic_angle_spread,
            "median_focal_length_spread_px": semantic_focal_spread,
        },
        "metric_qualification": {
            "status": "STABILITY_PASS_BUT_STRUCTURALLY_WITHHELD" if stability_pass else "WITHHELD",
            "stability_pass": stability_pass,
            "metric_values_publishable": metric_publishable,
            "structural_blockers": structural_blockers,
            "policy": "V0.3 never publishes ReleaseState; it quantifies calibration sensitivity and identifies which assumptions must be replaced by source-derived evidence.",
        },
        "summary": {
            "semantic_statuses": {r["semantic"]: r["status"] for r in semantic_runs},
            "outside_edges_release_speed_ci95": (semantic_runs[0].get("uncertainty") or {}).get("release_speed_mps_ci95"),
            "line_centers_release_speed_ci95": (semantic_runs[1].get("uncertainty") or {}).get("release_speed_mps_ci95"),
            "outside_edges_release_angle_ci95": (semantic_runs[0].get("uncertainty") or {}).get("release_elevation_angle_deg_ci95"),
            "line_centers_release_angle_ci95": (semantic_runs[1].get("uncertainty") or {}).get("release_elevation_angle_deg_ci95"),
            "cross_semantic_speed_spread_mps": semantic_speed_spread,
            "cross_semantic_angle_spread_deg": semantic_angle_spread,
            "metric_qualification_status": "STABILITY_PASS_BUT_STRUCTURALLY_WITHHELD" if stability_pass else "WITHHELD",
            "metric_values_publishable": False,
            "next_required_stage": "automatic source-derived backboard/rim line geometry + distortion/principal-point sensitivity + independent rim/court consistency",
        },
    }
