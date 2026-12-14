from __future__ import annotations

import copy
import unittest
from dataclasses import replace

from backend.p_eye_trajectory_kinematic_identity import (
    CONTRACT_VERSION,
    TrajectoryKinematicConfig,
    TrajectoryNode,
    _interpolated_outlier_node,
    _publish_segments,
    _quarantine_isolated_static_direct_islands,
    _rescue_direct_candidates_between_synthetic_neighbors,
    run_trajectory_kinematic_identity,
    trusted_flight_from_x4,
)


def true_xy(frame: int) -> tuple[float, float]:
    t = frame - 10
    return 100.0 + 6.0 * t, 220.0 - 7.0 * t + 0.16 * t * t


def candidate(frame: int, cid: str, x: float, y: float, *, conf=0.82, detector=0.92, sources=None, short=18.0):
    return {
        "observation_id": cid,
        "center_x_px": x,
        "center_y_px": y,
        "short_side_px": short,
        "raw_confidence": conf,
        "detector_score": detector,
        "sources": sources or ["eye_a", "eye_b"],
        "forward_support": 0.82,
        "backward_support": 0.82,
    }


def make_payloads(frame_count: int = 45):
    x1_track = []
    diagnostics = []
    x3_track = []
    for frame in range(frame_count):
        x, y = true_xy(frame)
        cid = f"f{frame}:true"
        x1_track.append({
            "frame_index": frame,
            "timestamp": frame / 30.0,
            "observation_type": "OBSERVED_MULTI_EYE",
            "observation_id": cid,
            "center_x_px": x,
            "center_y_px": y,
            "apparent_short_side_px": 18.0,
            "raw_confidence": 0.82,
            "detector_score": 0.92,
            "sources": ["eye_a", "eye_b"],
            "is_strong_anchor": frame % 2 == 0,
        })
        candidates = [candidate(frame, cid, x, y)]
        # A persistent static object near the eventual flight corridor.  It is
        # intentionally attractive to frame-local detection but should not
        # capture a moving-ball trajectory before a smooth arrival.
        if frame >= 14:
            candidates.append(candidate(
                frame,
                f"f{frame}:rimlike",
                260.0,
                126.0,
                conf=0.97,
                detector=0.99,
                sources=["eye_c", "eye_d", "eye_e"],
            ))
        diagnostics.append({"frame_index": frame, "candidates": candidates})
        x3_track.append({
            "frame_index": frame,
            "timestamp": frame / 30.0,
            "state": "FREE_FLIGHT" if frame > 10 else "SEPARATING" if frame == 10 else "HAND_COUPLED",
            "observation_type": "OBSERVED_MULTI_EYE",
            "decision_status": "SELECTED",
            "observation_id": cid,
            "center_x_px": x,
            "center_y_px": y,
            "apparent_short_side_px": 18.0,
            "raw_confidence": 0.82,
            "detector_score": 0.92,
            "sources": ["eye_a", "eye_b"],
            "selection_origin": "X3_AGREES_X1",
            "override_confirmation": "STRONG_DIRECT" if frame > 10 else None,
        })

    x1 = {
        "benchmark_id": "SYNTH_X4",
        "source_video_sha256": "sha",
        "track": x1_track,
        "diagnostics": diagnostics,
    }
    x2 = {
        "benchmark_id": "SYNTH_X4",
        "source_video_sha256": "sha",
        "human_ball_release": {
            "strict_release": {"frame": 10, "status": "ok"},
            "supporting_evidence": {"last_likely_contact_frame": 9},
        },
        "release_epoch": {"lower_frame": 9, "upper_frame": 10, "status": "INTERVAL"},
    }
    x3 = {
        "benchmark_id": "SYNTH_X4",
        "source_video_sha256": "sha",
        "track": x3_track,
    }
    return x1, x2, x3


class TrajectoryKinematicIdentityTest(unittest.TestCase):
    def test_smooth_x3_path_is_preserved(self):
        x1, x2, x3 = make_payloads()
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        self.assertEqual(result["contract_version"], CONTRACT_VERSION)
        self.assertEqual(result["status"], "AVAILABLE")
        self.assertEqual(result["summary"]["changed_from_x3_frame_count"], 0)

    def test_global_kinematics_rejects_static_rim_lock(self):
        x1, x2, x3 = make_payloads()
        # Frame-local X3 is hijacked by a static high-confidence object for a
        # short interval, then returns to the true ball.
        for frame in range(24, 28):
            item = x3["track"][frame]
            item.update({
                "observation_id": f"f{frame}:rimlike",
                "center_x_px": 260.0,
                "center_y_px": 126.0,
                "raw_confidence": 0.97,
                "detector_score": 0.99,
                "sources": ["eye_c", "eye_d", "eye_e"],
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        by_frame = {int(item["frame_index"]): item for item in result["track"]}
        corrected = 0
        for frame in range(24, 28):
            x, y = true_xy(frame)
            if abs(float(by_frame[frame]["center_x_px"]) - x) < 1.0 and abs(float(by_frame[frame]["center_y_px"]) - y) < 1.0:
                corrected += 1
        self.assertGreaterEqual(corrected, 3)
        self.assertGreaterEqual(result["summary"]["changed_from_x3_frame_count"], 3)
        self.assertLess(
            result["optimization"]["published_kinematic_cost"],
            result["optimization"]["baseline_kinematic_cost"],
        )

    def test_global_kinematics_rejects_midflight_stall(self):
        x1, x2, x3 = make_payloads()
        stall_x, stall_y = true_xy(18)
        for frame in (19, 20):
            x1["diagnostics"][frame]["candidates"].append(candidate(
                frame,
                f"f{frame}:stall",
                stall_x,
                stall_y,
                conf=0.96,
                detector=0.98,
                sources=["eye_c", "eye_d"],
            ))
            x3["track"][frame].update({
                "observation_id": f"f{frame}:stall",
                "center_x_px": stall_x,
                "center_y_px": stall_y,
                "raw_confidence": 0.96,
                "detector_score": 0.98,
                "sources": ["eye_c", "eye_d"],
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        by_frame = {int(item["frame_index"]): item for item in result["track"]}
        for frame in (19, 20):
            x, y = true_xy(frame)
            self.assertAlmostEqual(float(by_frame[frame]["center_x_px"]), x, delta=1.0)
            self.assertAlmostEqual(float(by_frame[frame]["center_y_px"]), y, delta=1.0)


    def test_static_island_quarantine_respects_interaction_guard(self):
        config = TrajectoryKinematicConfig()

        def node(frame: int, x: float, y: float, *, direct: bool = True, obs: str = "OBSERVED_MULTI_EYE"):
            return TrajectoryNode(
                frame_index=frame,
                timestamp=frame / 30.0,
                observation_id=(f"f{frame}:obs" if direct else None),
                center_x=x,
                center_y=y,
                short_side=18.0,
                raw_confidence=0.95 if direct else 0.0,
                detector_score=0.98 if direct else 0.0,
                sources=("eye_a", "eye_b") if direct else (),
                forward_support=0.8 if direct else 0.0,
                backward_support=0.8 if direct else 0.0,
                is_x3_selected=direct,
                direct=direct,
                observation_type=obs,
                origin="TEST",
            )

        left_anchor = node(20, 100.0, 100.0)
        right_anchor = node(24, 148.0, 100.0)
        left_synth = _interpolated_outlier_node(21, left_anchor, node(22, 124.0, 100.0))
        right_synth = _interpolated_outlier_node(23, node(22, 124.0, 100.0), right_anchor)
        contact_direct = node(22, 124.0, 132.0)
        proposed = {20: left_anchor, 21: left_synth, 22: contact_direct, 23: right_synth, 24: right_anchor}
        frames = [20, 21, 22, 23, 24]
        x3 = {frame: {"frame_index": frame, "state": "FREE_FLIGHT"} for frame in frames}
        support = {
            (22, contact_direct.observation_id, int(round(contact_direct.center_x * 10)), int(round(contact_direct.center_y * 10))):
            2 * config.static_cluster_min_frames
        }
        generated, records = _quarantine_isolated_static_direct_islands(
            proposed,
            frames,
            x3,
            support,
            [{"frames": [22], "reason": "ARRIVAL_CONDITIONED_INTERACTION_EVENT_GUARD"}],
            config,
        )
        self.assertEqual(generated, {})
        self.assertEqual(records, [])
        self.assertTrue(proposed[22].direct)

    def test_seed_tail_remains_correctable_when_early_direct_motion_stalls(self):
        x1, x2, x3 = make_payloads(frame_count=30)
        # The first five post-release direct observations (11..15) establish
        # the release-rooted seed.  The next two direct X3 points are a false
        # stall.  They must remain optimization targets rather than becoming
        # immutable seed support.
        stall_x, stall_y = true_xy(15)
        for frame in (16, 17):
            x3["track"][frame].update({
                "observation_id": f"f{frame}:early_stall",
                "center_x_px": stall_x,
                "center_y_px": stall_y,
                "raw_confidence": 0.97,
                "detector_score": 0.99,
                "sources": ["eye_c", "eye_d", "eye_e"],
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        self.assertEqual(result["seed_prior"]["support_frames"], [11, 12, 13, 14, 15])
        self.assertEqual(result["seed_prior"]["quarantined_tail_frames"], [16, 17])
        by_frame = {int(item["frame_index"]): item for item in result["track"]}
        for frame in (16, 17):
            x, y = true_xy(frame)
            self.assertAlmostEqual(float(by_frame[frame]["center_x_px"]), x, delta=1.0)
            self.assertAlmostEqual(float(by_frame[frame]["center_y_px"]), y, delta=1.0)

    def test_short_direct_stall_without_true_candidate_is_quarantined_as_nondirect(self):
        x1, x2, x3 = make_payloads(frame_count=30)
        stall_x, stall_y = true_xy(15)
        for frame in (16, 17):
            # Simulate the real failure class: every detector candidate agrees
            # on the same wrong/stalled location, so candidate re-ranking alone
            # cannot recover the ball.  X4 must be allowed to quarantine the
            # impossible direct run and publish only a non-direct bridge.
            x1["diagnostics"][frame]["candidates"] = [candidate(
                frame,
                f"f{frame}:stall_only",
                stall_x,
                stall_y,
                conf=0.98,
                detector=0.99,
                sources=["eye_c", "eye_d", "eye_e"],
            )]
            x3["track"][frame].update({
                "observation_id": f"f{frame}:stall_only",
                "center_x_px": stall_x,
                "center_y_px": stall_y,
                "raw_confidence": 0.98,
                "detector_score": 0.99,
                "sources": ["eye_c", "eye_d", "eye_e"],
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        by_frame = {int(item["frame_index"]): item for item in result["track"]}
        self.assertEqual(result["seed_prior"]["support_frames"], [11, 12, 13, 14, 15])
        for frame in (16, 17):
            self.assertEqual(by_frame[frame]["observation_type"], "INTERPOLATED_X4_KINEMATIC_OUTLIER")
            self.assertEqual(by_frame[frame]["override_confirmation"], "X4_KINEMATIC_OUTLIER_QUARANTINE")
        self.assertEqual(
            result["correction_diagnostics"]["kinematic_outlier_quarantine_frames"],
            [16, 17],
        )
        trusted = trusted_flight_from_x4(result, 10)
        if trusted.get("status") == "AVAILABLE":
            self.assertNotIn(16, trusted.get("frames") or [])
            self.assertNotIn(17, trusted.get("frames") or [])

    def test_arrival_conditioned_static_interaction_preserves_direct_contact(self):
        x1, x2, x3 = make_payloads(frame_count=40)
        # A persistent image-space locus models rim/backboard/net structure.
        # The ball arrives there from a smooth direct approach, then its local
        # contact motion is non-ballistic. Ordinary free-flight smoothing must
        # not relabel those direct contact observations as detector outliers.
        contact = {
            29: (true_xy(29)[0] - 4.0, true_xy(29)[1] - 16.0),
            30: (true_xy(30)[0] - 2.4, true_xy(30)[1] - 9.6),
        }
        static_x, static_y = contact[29]
        for frame in range(18, 40):
            x1["diagnostics"][frame]["candidates"].append(candidate(
                frame,
                f"f{frame}:contact_static",
                static_x,
                static_y,
                conf=0.97,
                detector=0.99,
                sources=["eye_c", "eye_d", "eye_e"],
            ))
        for frame, (x, y) in contact.items():
            cid = f"f{frame}:contact_true"
            x1["diagnostics"][frame]["candidates"] = [
                c for c in x1["diagnostics"][frame]["candidates"]
                if not c["observation_id"].endswith(":true")
            ]
            x1["diagnostics"][frame]["candidates"].insert(0, candidate(frame, cid, x, y))
            x1["track"][frame].update({
                "observation_id": cid,
                "center_x_px": x,
                "center_y_px": y,
            })
            x3["track"][frame].update({
                "observation_id": cid,
                "center_x_px": x,
                "center_y_px": y,
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })

        result = run_trajectory_kinematic_identity(x1, x2, x3)
        by_frame = {int(item["frame_index"]): item for item in result["track"]}
        observed_types = {"OBSERVED_MULTI_EYE", "OBSERVED_LOW_CONF_RESCUED", "OBSERVED_SINGLE_EYE"}
        for frame, (x, y) in contact.items():
            self.assertIn(by_frame[frame]["observation_type"], observed_types)
            self.assertAlmostEqual(float(by_frame[frame]["center_x_px"]), x, delta=1.0)
            self.assertAlmostEqual(float(by_frame[frame]["center_y_px"]), y, delta=1.0)
            self.assertNotIn(
                frame,
                result["correction_diagnostics"]["kinematic_outlier_quarantine_frames"],
            )
        self.assertIn(29, result["correction_diagnostics"]["interaction_event_guard_frames"])

    def test_interaction_guard_precedence_blocks_overlapping_wider_quarantine(self):
        x1, x2, x3 = make_payloads(frame_count=40)
        # Regression for real TEST01: a 2-frame outlier candidate may begin
        # one frame before the interaction guard itself. Once any frame in the
        # wider candidate is protected as a genuine arrival/contact event, the
        # whole overlapping quarantine must lose publication priority.
        contact = {
            29: (true_xy(29)[0] - 4.0, true_xy(29)[1] - 24.0),
            30: (true_xy(30)[0] - 2.4, true_xy(30)[1] - 9.6),
        }
        static_x, static_y = contact[29]
        for frame in range(18, 40):
            x1["diagnostics"][frame]["candidates"].append(candidate(
                frame,
                f"f{frame}:contact_static",
                static_x,
                static_y,
                conf=0.97,
                detector=0.99,
                sources=["eye_c", "eye_d", "eye_e"],
            ))
        for frame, (x, y) in contact.items():
            cid = f"f{frame}:contact_true"
            x1["diagnostics"][frame]["candidates"] = [
                c for c in x1["diagnostics"][frame]["candidates"]
                if not c["observation_id"].endswith(":true")
            ]
            x1["diagnostics"][frame]["candidates"].insert(0, candidate(frame, cid, x, y))
            x1["track"][frame].update({
                "observation_id": cid,
                "center_x_px": x,
                "center_y_px": y,
            })
            x3["track"][frame].update({
                "observation_id": cid,
                "center_x_px": x,
                "center_y_px": y,
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })

        result = run_trajectory_kinematic_identity(x1, x2, x3)
        guarded = set(result["correction_diagnostics"]["interaction_event_guard_frames"])
        quarantined = set(result["correction_diagnostics"]["kinematic_outlier_quarantine_frames"])
        self.assertTrue(guarded)
        self.assertFalse(guarded & quarantined)

    def test_interaction_guard_protects_pre_event_approach_window(self):
        x1, x2, x3 = make_payloads(frame_count=40)
        # Regression for real TEST01 after V0.4: once contact at frame 29 is
        # recognized, a two-frame quarantine at 27..28 must not creep into the
        # incoming approach.  The protected look-back equals the maximum
        # short-quarantine span, so the event guard owns both the contact and
        # the publication context immediately entering it.
        contact = {
            29: (true_xy(29)[0] - 4.0, true_xy(29)[1] - 24.0),
            30: (true_xy(30)[0] - 2.4, true_xy(30)[1] - 9.6),
        }
        static_x, static_y = contact[29]
        for frame in range(18, 40):
            x1["diagnostics"][frame]["candidates"].append(candidate(
                frame,
                f"f{frame}:contact_static",
                static_x,
                static_y,
                conf=0.97,
                detector=0.99,
                sources=["eye_c", "eye_d", "eye_e"],
            ))
        for frame, (x, y) in contact.items():
            cid = f"f{frame}:contact_true"
            x1["diagnostics"][frame]["candidates"] = [
                c for c in x1["diagnostics"][frame]["candidates"]
                if not c["observation_id"].endswith(":true")
            ]
            x1["diagnostics"][frame]["candidates"].insert(0, candidate(frame, cid, x, y))
            x1["track"][frame].update({"observation_id": cid, "center_x_px": x, "center_y_px": y})
            x3["track"][frame].update({
                "observation_id": cid,
                "center_x_px": x,
                "center_y_px": y,
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })

        # A plausible but locally distorted direct approach. V0.4 quarantines
        # 27..28 even though 29 has already been identified as genuine contact.
        for frame, dx, dy in ((27, -18.0, 10.0), (28, -12.0, 8.0)):
            x, y = true_xy(frame)
            cid = f"f{frame}:pre_event_direct"
            x1["diagnostics"][frame]["candidates"] = [candidate(
                frame, cid, x + dx, y + dy, conf=0.95, detector=0.98, sources=["eye_a", "eye_b"]
            )]
            x1["track"][frame].update({"observation_id": cid, "center_x_px": x + dx, "center_y_px": y + dy})
            x3["track"][frame].update({
                "observation_id": cid,
                "center_x_px": x + dx,
                "center_y_px": y + dy,
                "selection_origin": "X3_CONFIRMED_OVERRIDE",
                "override_confirmation": "INDEPENDENT_PHYSICS_DIRECT",
            })

        result = run_trajectory_kinematic_identity(x1, x2, x3)
        guarded = set(result["correction_diagnostics"]["interaction_event_guard_frames"])
        pre_roll = set(result["correction_diagnostics"]["interaction_event_pre_roll_frames"])
        quarantined = set(result["correction_diagnostics"]["kinematic_outlier_quarantine_frames"])
        self.assertIn(29, guarded)
        self.assertTrue({27, 28}.issubset(pre_roll))
        self.assertFalse({27, 28} & quarantined)
        reasons = {record.get("reason") for record in result["correction_diagnostics"]["interaction_event_guard_records"]}
        self.assertIn("ARRIVAL_CONDITIONED_INTERACTION_PRE_ROLL", reasons)

    def test_isolated_static_direct_island_between_synthetic_neighbors_is_quarantined(self):
        config = TrajectoryKinematicConfig()

        def node(frame: int, x: float, y: float, *, direct: bool = True, obs: str = "OBSERVED_MULTI_EYE"):
            return TrajectoryNode(
                frame_index=frame,
                timestamp=frame / 30.0,
                observation_id=(f"f{frame}:obs" if direct else None),
                center_x=x,
                center_y=y,
                short_side=18.0,
                raw_confidence=0.95 if direct else 0.0,
                detector_score=0.98 if direct else 0.0,
                sources=("eye_a", "eye_b") if direct else (),
                forward_support=0.8 if direct else 0.0,
                backward_support=0.8 if direct else 0.0,
                is_x3_selected=direct,
                direct=direct,
                observation_type=obs,
                origin="TEST",
            )

        left_anchor = node(20, 100.0, 100.0)
        right_anchor = node(24, 148.0, 100.0)
        left_synth = _interpolated_outlier_node(21, left_anchor, node(22, 124.0, 100.0))
        right_synth = _interpolated_outlier_node(23, node(22, 124.0, 100.0), right_anchor)
        # Direct detector island is a persistent static distractor far from
        # the short bridge implied by the surrounding uncertain flight.
        static_direct = node(22, 124.0, 132.0)
        proposed = {
            20: left_anchor,
            21: left_synth,
            22: static_direct,
            23: right_synth,
            24: right_anchor,
        }
        frames = [20, 21, 22, 23, 24]
        x3 = {frame: {"frame_index": frame, "state": "FREE_FLIGHT"} for frame in frames}
        support = {
            (22, static_direct.observation_id, int(round(static_direct.center_x * 10)), int(round(static_direct.center_y * 10))):
            2 * config.static_cluster_min_frames
        }
        generated, records = _quarantine_isolated_static_direct_islands(
            proposed,
            frames,
            x3,
            support,
            [],
            config,
        )
        self.assertIn(22, generated)
        self.assertEqual(proposed[22].observation_type, "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE")
        self.assertFalse(proposed[22].direct)
        self.assertEqual(records[0]["reason"], "ISOLATED_STATIC_DIRECT_ISLAND_QUARANTINE")

        # The three-frame synthetic island is intentionally publishable only
        # under this special bounded static-island pattern.
        baseline = {
            20: left_anchor,
            21: node(21, 112.0, 126.0),
            22: static_direct,
            23: node(23, 136.0, 126.0),
            24: right_anchor,
        }
        accepted, accepted_segments, _ = _publish_segments(frames, proposed, baseline, config)
        self.assertTrue({21, 22, 23}.issubset(accepted))
        self.assertTrue(accepted_segments)

    def test_bidirectional_candidate_rescue_reselects_detector_and_reflows_future_synthetic(self):
        config = TrajectoryKinematicConfig()

        def node(frame: int, x: float, y: float, *, direct: bool = True, obs_id: str | None = None, origin: str = "TEST"):
            return TrajectoryNode(
                frame_index=frame,
                timestamp=frame / 30.0,
                observation_id=(obs_id if direct else None),
                center_x=x,
                center_y=y,
                short_side=18.0,
                raw_confidence=0.90 if direct else 0.0,
                detector_score=0.95 if direct else 0.0,
                sources=("eye_a", "eye_b") if direct else (),
                forward_support=0.8 if direct else 0.0,
                backward_support=0.8 if direct else 0.0,
                is_x3_selected=direct,
                direct=direct,
                observation_type="OBSERVED_MULTI_EYE" if direct else "INTERPOLATED_X4_KINEMATIC_GAP",
                origin=origin,
            )

        left_anchor = node(20, 100.0, 100.0, obs_id="f20:left")
        # Incoming branch continues leftward into a collision-like uncertainty.
        left_synthetic = node(21, 90.0, 100.0, direct=False, origin="X4_KINEMATIC_INTERPOLATION")
        wrong_direct = node(22, 70.0, 100.0, obs_id="f22:wrong")
        right_synthetic = node(23, 110.0, 100.0, direct=False, origin="X4_KINEMATIC_OUTLIER_QUARANTINE")
        right_synthetic = replace(
            right_synthetic,
            observation_type="INTERPOLATED_X4_KINEMATIC_OUTLIER",
        )
        right_anchor = node(24, 140.0, 100.0, obs_id="f24:right")
        rescued_direct = node(22, 120.0, 100.0, obs_id="f22:true")

        proposed = {
            20: left_anchor,
            21: left_synthetic,
            22: wrong_direct,
            23: right_synthetic,
            24: right_anchor,
        }
        frames = [20, 21, 22, 23, 24]
        pools = {22: [wrong_direct, rescued_direct]}
        x3 = {frame: {"frame_index": frame, "state": "FREE_FLIGHT"} for frame in frames}

        rescued, records, reflowed = _rescue_direct_candidates_between_synthetic_neighbors(
            proposed, frames, pools, x3, [], config
        )
        self.assertIn(22, rescued)
        self.assertEqual(proposed[22].observation_id, "f22:true")
        self.assertTrue(proposed[22].direct)
        self.assertEqual(proposed[22].origin, "X4_BIDIRECTIONAL_CANDIDATE_RESCUE")
        self.assertEqual(reflowed, [23])
        self.assertAlmostEqual(proposed[23].center_x, 130.0, delta=1e-6)
        # Preserve the incoming synthetic branch; only future derived points reflow.
        self.assertAlmostEqual(proposed[21].center_x, 90.0, delta=1e-6)
        self.assertEqual(records[0]["reason"], "BIDIRECTIONAL_SYNTHETIC_SANDWICH_CANDIDATE_RESCUE")

        # A three-frame correction with one real rescued detector observation
        # and two synthetic neighbors is publishable when bounded by direct anchors.
        baseline = {
            20: left_anchor,
            21: node(21, 70.0, 118.0, obs_id="f21:bad"),
            22: wrong_direct,
            23: node(23, 90.0, 118.0, obs_id="f23:bad"),
            24: right_anchor,
        }
        accepted, accepted_segments, _ = _publish_segments(frames, proposed, baseline, config)
        self.assertTrue({21, 22, 23}.issubset(accepted))
        self.assertEqual(accepted_segments[0]["bidirectional_candidate_rescue_count"], 1)

    def test_short_x4_interpolation_is_not_direct_trusted_flight(self):
        x1, x2, x3 = make_payloads(frame_count=30)
        # Remove every detector candidate at frame 22 and make X3 missing too.
        x1["diagnostics"][22]["candidates"] = []
        x3["track"][22].update({
            "observation_type": "MISSING",
            "decision_status": "AMBIGUOUS",
            "observation_id": None,
            "center_x_px": None,
            "center_y_px": None,
            "apparent_short_side_px": None,
            "raw_confidence": None,
            "detector_score": None,
            "sources": [],
        })
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        item = result["track"][22]
        # Depending on publication gain the layer may publish its short bridge
        # or conservatively preserve X3 missing; either way it must not turn a
        # synthesized point into direct detector evidence.
        self.assertNotIn(item.get("observation_type"), {"OBSERVED_MULTI_EYE", "OBSERVED_LOW_CONF_RESCUED", "OBSERVED_SINGLE_EYE"})
        trusted = trusted_flight_from_x4(result, 10)
        if trusted.get("status") == "AVAILABLE":
            self.assertNotIn(22, trusted.get("frames") or [])

    def test_abstains_when_release_seed_is_not_direct_enough(self):
        x1, x2, x3 = make_payloads(frame_count=25)
        for frame in range(11, 25):
            x3["track"][frame]["observation_type"] = "INTERPOLATED_X3_FLIGHT"
            x3["track"][frame]["sources"] = []
            x3["track"][frame]["override_confirmation"] = "TEMPORAL_INTERPOLATED_FLIGHT_BRIDGE"
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        self.assertEqual(result["status"], "ABSTAINED_NO_RELEASE_SEED")
        self.assertEqual(result["summary"]["changed_from_x3_frame_count"], 0)

    def test_static_locus_is_not_forbidden_when_motion_arrives_smoothly(self):
        x1, x2, x3 = make_payloads(frame_count=36)
        # Add a persistent candidate exactly where the true trajectory passes at
        # frame 28. X4 should not invent a correction solely because that image
        # locus is static across detector proposals.
        target_x, target_y = true_xy(28)
        for frame in range(18, 36):
            x1["diagnostics"][frame]["candidates"].append(candidate(
                frame,
                f"f{frame}:static_at_future_ball",
                target_x,
                target_y,
                conf=0.95,
                detector=0.97,
                sources=["eye_c", "eye_d"],
            ))
        result = run_trajectory_kinematic_identity(x1, x2, x3)
        by_frame = {int(item["frame_index"]): item for item in result["track"]}
        self.assertEqual(by_frame[28]["observation_id"], "f28:true")


if __name__ == "__main__":
    unittest.main()
