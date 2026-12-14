from __future__ import annotations

import unittest

from backend.p_eye_state_aware_fusion import (
    ShotState,
    StateAwareFusionConfig,
    _bridge_release_epoch_prefix,
    _bridge_short_rejected_flight_gaps,
    _fit_independent_flight_prior,
    _fit_physics_prior,
    _free_flight_override_guard,
    _hard_reachable,
    _override_frame_confirmations,
    _state_by_frame,
    build_candidates,
    run_state_aware_offline_fusion,
    trusted_flight_from_x3,
)


def x1_candidate(
    frame: int,
    cid: str,
    x: float,
    y: float,
    *,
    conf: float = 0.8,
    detector: float = 0.9,
    sources=None,
    short_side: float = 20.0,
):
    return {
        "observation_id": cid,
        "center_x_px": x,
        "center_y_px": y,
        "short_side_px": short_side,
        "raw_confidence": conf,
        "detector_score": detector,
        "sources": sources or ["a", "b"],
        "forward_support": 0.8,
        "backward_support": 0.8,
    }


def make_x1(frame_count: int = 30, distractor: bool = True):
    track = []
    diagnostics = []
    for frame in range(frame_count):
        true_x = 100.0 + 5.0 * frame
        true_y = 220.0 - 4.0 * frame + 0.12 * frame * frame
        true_id = f"f{frame}:true"
        track.append({
            "frame_index": frame,
            "timestamp": frame / 30.0,
            "observation_type": "OBSERVED_MULTI_EYE",
            "observation_id": true_id,
            "center_x_px": true_x,
            "center_y_px": true_y,
            "apparent_short_side_px": 20.0,
            "raw_confidence": 0.8,
            "detector_score": 0.9,
            "sources": ["a", "b"],
            "is_strong_anchor": frame >= 10 and frame % 2 == 0,
        })
        candidates = [x1_candidate(frame, true_id, true_x, true_y)]
        if distractor:
            candidates.append(
                x1_candidate(
                    frame,
                    f"f{frame}:bad",
                    400.0 - 2.0 * frame,
                    80.0 + frame,
                    conf=0.95,
                    detector=0.97,
                    sources=["c", "d"],
                )
            )
        diagnostics.append({"frame_index": frame, "candidates": candidates})
    return {
        "benchmark_id": "SYNTH",
        "source_video_sha256": "abc",
        "track": track,
        "diagnostics": diagnostics,
    }


def make_x2(frame_count: int = 30):
    sequence = []
    for frame in range(6, 18):
        if frame <= 9:
            state = "LIKELY_CONTACT"
            wrist = [100.0 + 5.0 * frame - 2.0, 220.0 - 4.0 * frame + 0.12 * frame * frame + 2.0]
        elif frame <= 11:
            state = "SEPARATING"
            wrist = [145.0, 190.0]
        else:
            state = "NO_CONTACT"
            wrist = [145.0, 190.0]
        sequence.append({"frame": frame, "contact_state": state, "wrist": wrist})
    return {
        "benchmark_id": "SYNTH",
        "source_video_sha256": "abc",
        "human_ball_release": {
            "contact_state_sequence": sequence,
            "supporting_evidence": {"last_likely_contact_frame": 9},
            "strict_release": {"frame": 11, "status": "ok"},
        },
        "release_epoch": {"lower_frame": 9, "upper_frame": 11, "status": "INTERVAL"},
    }


class StateAwareFusionTest(unittest.TestCase):
    def test_state_sequence_uses_unknown_outside_human_ball_support(self):
        states = _state_by_frame(make_x2(), make_x1())
        self.assertEqual(states[0], ShotState.PRE_RELEASE_UNKNOWN)
        self.assertEqual(states[8], ShotState.HAND_COUPLED)
        self.assertEqual(states[10], ShotState.SEPARATING)
        self.assertEqual(states[12], ShotState.FREE_FLIGHT)

    def test_hand_and_physics_reject_high_confidence_distractor(self):
        result = run_state_aware_offline_fusion(make_x1(), make_x2())
        selected = [item for item in result["track"] if item["observation_id"]]
        true_count = sum(str(item["observation_id"]).endswith(":true") for item in selected)
        self.assertGreaterEqual(true_count, 27)
        self.assertEqual(result["physics_prior"]["status"], "AVAILABLE")

    def test_hard_gate_blocks_stable_far_branch(self):
        x1 = make_x1(distractor=False)
        # Starting at frame 12, inject a stable two-eye distractor hundreds of
        # pixels away.  Its long-term stability must never compensate for the
        # first impossible identity jump.
        for frame_diag in x1["diagnostics"]:
            frame = frame_diag["frame_index"]
            if frame >= 12:
                frame_diag["candidates"].append(
                    x1_candidate(
                        frame,
                        f"f{frame}:far",
                        620.0 + 0.5 * frame,
                        170.0,
                        conf=0.95,
                        detector=1.0,
                        sources=["c", "d", "e"],
                    )
                )
        result = run_state_aware_offline_fusion(x1, make_x2())
        self.assertTrue(all(not str(item.get("observation_id")).endswith(":far") for item in result["track"]))
        self.assertGreater(result["summary"]["hard_gate_rejected_unique_edge_count"], 0)

    def test_localization_uncertainty_keeps_strong_fast_candidate_reachable(self):
        x1 = make_x1(frame_count=3, distractor=False)
        candidates = build_candidates(x1)
        previous = candidates[0][0]
        candidate = candidates[1][0]
        # Move the next observation just beyond the raw X1 speed envelope but
        # still within one apparent-ball-diameter localization allowance.
        object.__setattr__(candidate, "center_x", previous.center_x + 75.0)
        self.assertTrue(_hard_reachable(previous, candidate, StateAwareFusionConfig()))

    def test_unconfirmed_detector_branch_preserves_x1_interpolation(self):
        x1 = make_x1(frame_count=8, distractor=False)
        # X1 deliberately interpolated frame 3.  Diagnostics contain only a
        # weak, distant detector candidate.  X3 must keep interpolation
        # provenance instead of converting that weak candidate into an
        # observed ball.
        x1["track"][3] = {
            "frame_index": 3,
            "timestamp": 3 / 30.0,
            "observation_type": "INTERPOLATED",
            "observation_id": None,
            "center_x_px": 115.0,
            "center_y_px": 209.08,
            "apparent_short_side_px": 20.0,
            "sources": [],
            "is_strong_anchor": False,
        }
        x1["diagnostics"][3]["candidates"] = [
            x1_candidate(3, "f3:weak", 430.0, 80.0, conf=0.04, detector=0.20, sources=["c", "d"])
        ]
        result = run_state_aware_offline_fusion(x1, make_x2(frame_count=8))
        item = result["track"][3]
        self.assertEqual(item["observation_type"], "INTERPOLATED")
        self.assertEqual(item["selection_origin"], "X1_SAFETY_FALLBACK")

    def test_strong_direct_single_frame_can_correct_x1(self):
        x1 = make_x1(frame_count=8, distractor=False)
        # At frame 3 X1 selected a weak nearby candidate, while a strong
        # multi-eye candidate remains kinematically reachable from both sides.
        weak = x1_candidate(3, "f3:weak", 114.0, 207.0, conf=0.04, detector=0.05, sources=["a"])
        strong = x1_candidate(3, "f3:strong", 118.0, 211.0, conf=0.85, detector=1.0, sources=["a", "b", "c"])
        x1["track"][3].update({
            "observation_id": "f3:weak",
            "center_x_px": 114.0,
            "center_y_px": 207.0,
            "raw_confidence": 0.04,
            "detector_score": 0.05,
            "sources": ["a"],
            "is_strong_anchor": False,
        })
        x1["diagnostics"][3]["candidates"] = [weak, strong]
        result = run_state_aware_offline_fusion(x1, make_x2(frame_count=8))
        item = result["track"][3]
        self.assertEqual(item["observation_id"], "f3:strong")
        self.assertEqual(item["selection_origin"], "X3_CONFIRMED_OVERRIDE")
        self.assertEqual(item["override_confirmation"], "STRONG_DIRECT")

    def test_reacquisition_survives_short_gap_when_x1_is_missing_too(self):
        x1 = make_x1(distractor=False)
        frame = 14
        x1["diagnostics"][frame]["candidates"] = []
        x1["track"][frame] = {
            "frame_index": frame,
            "timestamp": frame / 30.0,
            "observation_type": "MISSING",
            "observation_id": None,
            "center_x_px": None,
            "center_y_px": None,
            "apparent_short_side_px": None,
            "sources": [],
            "is_strong_anchor": False,
        }
        result = run_state_aware_offline_fusion(x1, make_x2())
        self.assertEqual(result["track"][frame]["observation_type"], "MISSING")
        self.assertIn(15, result["summary"]["reacquisition_frames"])

    def test_near_rim_does_not_activate_without_rim_evidence(self):
        result = run_state_aware_offline_fusion(make_x1(), make_x2())
        self.assertEqual(result["state_context"]["near_rim_evidence_available"], False)
        self.assertEqual(result["state_context"]["state_counts"]["NEAR_RIM"], 0)


    def test_strong_direct_does_not_blanket_confirm_weak_tail(self):
        config = StateAwareFusionConfig()
        choices = [
            # One strong direct alternative at the start.
            type("C", (), {})(),
        ]
        # Reuse the real Candidate construction path through build_candidates so
        # the test does not invent a parallel evidence schema.
        x1 = make_x1(frame_count=5, distractor=False)
        candidates = build_candidates(x1)
        strong = candidates[0][0]
        object.__setattr__(strong, "raw_confidence", 0.9)
        object.__setattr__(strong, "detector_score", 0.95)
        object.__setattr__(strong, "sources", ("a", "b"))
        weak1 = candidates[1][0]
        object.__setattr__(weak1, "raw_confidence", 0.05)
        object.__setattr__(weak1, "detector_score", 0.2)
        object.__setattr__(weak1, "sources", ("a", "b"))
        weak2 = candidates[2][0]
        object.__setattr__(weak2, "raw_confidence", 0.04)
        object.__setattr__(weak2, "detector_score", 0.1)
        object.__setattr__(weak2, "sources", ("a", "b"))
        confirmations = _override_frame_confirmations([strong, weak1, weak2], config)
        self.assertEqual(confirmations, ["STRONG_DIRECT", None, None])

    def test_trusted_flight_can_seed_physics_without_strong_anchors(self):
        x1 = make_x1(frame_count=30, distractor=False)
        for item in x1["track"]:
            item["is_strong_anchor"] = False
        x2 = make_x2()
        x2["trusted_flight"] = {
            "status": "AVAILABLE",
            "frames": list(range(12, 22)),
        }
        prior = _fit_physics_prior(x1, x2, 11, StateAwareFusionConfig())
        self.assertIsNotNone(prior)
        self.assertEqual(prior["support_source"], "X2_TRUSTED_FLIGHT")
        self.assertGreaterEqual(prior["support_count"], 5)

    def test_free_flight_override_cannot_be_more_hand_coupled_than_x1(self):
        x1 = make_x1(frame_count=20, distractor=False)
        candidates = build_candidates(x1)
        chosen = candidates[12][0]
        x1_item = dict(x1["track"][12])
        # Move X1 farther from the wrist while leaving the alternative close to it.
        wrist = (chosen.center_x, chosen.center_y)
        x1_item["center_x_px"] = chosen.center_x + 100.0
        reason = _free_flight_override_guard(
            chosen,
            x1_item,
            ShotState.FREE_FLIGHT,
            wrist,
            None,
            StateAwareFusionConfig(),
            chosen.timestamp,
        )
        self.assertEqual(reason, "REJECTED_FREE_FLIGHT_HAND_TETHER")

    def test_free_flight_override_cannot_be_less_physics_consistent_than_x1(self):
        x1 = make_x1(frame_count=30, distractor=False)
        x2 = make_x2()
        x2["trusted_flight"] = {
            "status": "AVAILABLE",
            "frames": list(range(12, 22)),
        }
        prior = _fit_physics_prior(x1, x2, 11, StateAwareFusionConfig())
        self.assertIsNotNone(prior)
        candidates = build_candidates(x1)
        chosen = candidates[15][0]
        object.__setattr__(chosen, "center_x", chosen.center_x + 160.0)
        x1_item = dict(x1["track"][15])
        reason = _free_flight_override_guard(
            chosen,
            x1_item,
            ShotState.FREE_FLIGHT,
            None,
            prior,
            StateAwareFusionConfig(),
            chosen.timestamp,
        )
        self.assertEqual(reason, "REJECTED_FREE_FLIGHT_PHYSICS")


    def test_independent_bootstrap_does_not_use_x2_trusted_flight_as_truth(self):
        x1 = make_x1(frame_count=30, distractor=False)
        x2 = make_x2()
        # X2 TrustedFlight is deliberately present, but X3.3 must not use it as
        # trajectory truth because it is derived from the X1 selected identity.
        x2["trusted_flight"] = {
            "status": "AVAILABLE",
            "frames": list(range(12, 22)),
        }
        candidates = build_candidates(x1)
        states = _state_by_frame(x2, x1)
        wrists = {
            int(item["frame"]): tuple(item["wrist"])
            for item in x2["human_ball_release"]["contact_state_sequence"]
        }
        prior = _fit_independent_flight_prior(
            candidates, states, wrists, x2, StateAwareFusionConfig()
        )
        self.assertIsNotNone(prior)
        self.assertEqual(prior["support_source"], "INDEPENDENT_HUMAN_BALL_BOOTSTRAP")
        self.assertEqual(prior["bootstrap_anchor_frame"], 9)
        self.assertEqual(prior["support_frames"], [12, 13, 14, 15, 16])

    def test_independent_bootstrap_can_rescue_post_release_x1_identity_hijack(self):
        x1 = make_x1(frame_count=30, distractor=True)
        # Simulate the TEST_04 failure class: X1 is correct through contact and
        # separation, then its selected identity jumps to a stable multi-eye
        # distractor after release. The candidate pool still contains the ball.
        for frame in range(12, 24):
            bad = next(
                item for item in x1["diagnostics"][frame]["candidates"]
                if item["observation_id"] == f"f{frame}:bad"
            )
            x1["track"][frame].update({
                "observation_id": bad["observation_id"],
                "center_x_px": bad["center_x_px"],
                "center_y_px": bad["center_y_px"],
                "apparent_short_side_px": bad["short_side_px"],
                "raw_confidence": bad["raw_confidence"],
                "detector_score": bad["detector_score"],
                "sources": bad["sources"],
                "is_strong_anchor": False,
            })
        x2 = make_x2()
        # This self-derived window would be unsafe as a prior. It is included to
        # verify that X3.3 ignores it for physics bootstrap.
        x2["trusted_flight"] = {"status": "AVAILABLE", "frames": list(range(12, 22))}

        result = run_state_aware_offline_fusion(x1, x2)
        self.assertEqual(result["physics_prior"]["support_source"], "INDEPENDENT_HUMAN_BALL_BOOTSTRAP")
        rescued = [
            item for item in result["track"]
            if 12 <= item["frame_index"] <= 20
            and str(item.get("observation_id") or "").endswith(":true")
        ]
        self.assertGreaterEqual(len(rescued), 7)
        self.assertGreater(result["summary"]["changed_from_x1_frame_count"], 0)


    def test_independent_physics_can_confirm_weak_observed_flight_bridge(self):
        x1 = make_x1(frame_count=30, distractor=True)
        # Correct multi-eye evidence establishes an independent prior on 12-16.
        # After that, the true ball becomes weak/single-eye while X1 follows a
        # strong stable distractor. X3.4 should keep the observed true ball when
        # it is more consistent with the independent prior instead of falling
        # back to the wrong X1 identity.
        for frame in range(12, 24):
            bad = next(
                item for item in x1["diagnostics"][frame]["candidates"]
                if item["observation_id"] == f"f{frame}:bad"
            )
            x1["track"][frame].update({
                "observation_id": bad["observation_id"],
                "center_x_px": bad["center_x_px"],
                "center_y_px": bad["center_y_px"],
                "apparent_short_side_px": bad["short_side_px"],
                "raw_confidence": bad["raw_confidence"],
                "detector_score": bad["detector_score"],
                "sources": bad["sources"],
                "is_strong_anchor": False,
            })
            if frame >= 17:
                true = next(
                    item for item in x1["diagnostics"][frame]["candidates"]
                    if item["observation_id"] == f"f{frame}:true"
                )
                true["raw_confidence"] = 0.18
                true["detector_score"] = 0.72
                true["sources"] = ["a"]

        result = run_state_aware_offline_fusion(x1, make_x2())
        bridged = [
            item for item in result["track"]
            if 17 <= item["frame_index"] <= 20
            and str(item.get("observation_id") or "").endswith(":true")
            and item.get("override_confirmation") == "INDEPENDENT_PHYSICS_DIRECT"
        ]
        self.assertGreaterEqual(len(bridged), 3)

    def test_short_rejected_gap_between_confirmed_flight_overrides_can_bridge(self):
        x1 = make_x1(frame_count=6, distractor=False)
        candidates = build_candidates(x1)
        segment_frames = [1, 2, 3, 4]
        segment_choices = [candidates[frame][0] for frame in segment_frames]

        for frame in (2, 3):
            x1["track"][frame]["center_x_px"] += 180.0
            x1["track"][frame]["center_y_px"] += 160.0
            x1["track"][frame]["observation_id"] = f"f{frame}:x1_bad"

        status = {
            1: "STRONG_DIRECT",
            2: "REJECTED_UNCONFIRMED",
            3: "REJECTED_UNCONFIRMED",
            4: "STRONG_DIRECT",
        }
        states = {frame: ShotState.FREE_FLIGHT for frame in segment_frames}
        selected_x1 = {int(item["frame_index"]): item for item in x1["track"]}
        timestamps = {int(item["frame_index"]): float(item["timestamp"]) for item in x1["track"]}
        prior = {"support_source": "INDEPENDENT_HUMAN_BALL_BOOTSTRAP"}

        _bridge_short_rejected_flight_gaps(
            segment_frames,
            segment_choices,
            status,
            states,
            prior,
            selected_x1,
            timestamps,
            StateAwareFusionConfig(),
        )
        self.assertEqual(status[2], "TEMPORAL_PHYSICS_BRIDGE")
        self.assertEqual(status[3], "TEMPORAL_PHYSICS_BRIDGE")



    def test_release_epoch_prefix_can_bridge_wrong_x1_fallback(self):
        x1 = make_x1(frame_count=20, distractor=True)
        x2 = make_x2()
        candidates = build_candidates(x1)

        # Human-Ball says frame 9 is the last likely contact and frames 10-11
        # are separating. X1 falls onto a far distractor there, while the X3
        # beam candidate remains close to the shooting wrist and connects to a
        # confirmed true-ball observation at frame 12.
        for frame in (10, 11):
            bad = next(
                item for item in x1["diagnostics"][frame]["candidates"]
                if item["observation_id"] == f"f{frame}:bad"
            )
            x1["track"][frame].update({
                "observation_id": bad["observation_id"],
                "center_x_px": bad["center_x_px"],
                "center_y_px": bad["center_y_px"],
                "apparent_short_side_px": bad["short_side_px"],
                "raw_confidence": bad["raw_confidence"],
                "detector_score": bad["detector_score"],
                "sources": bad["sources"],
                "is_strong_anchor": False,
            })

        segment_frames = [10, 11, 12]
        segment_choices = [
            next(item for item in candidates[frame] if item.observation_id == f"f{frame}:true")
            for frame in segment_frames
        ]
        status = {
            10: "REJECTED_UNCONFIRMED",
            11: "REJECTED_UNCONFIRMED",
            12: "STRONG_DIRECT",
        }
        states = _state_by_frame(x2, x1)
        wrists = {
            int(item["frame"]): tuple(item["wrist"])
            for item in x2["human_ball_release"]["contact_state_sequence"]
        }
        selected_x1 = {int(item["frame_index"]): item for item in x1["track"]}
        timestamps = {int(item["frame_index"]): float(item["timestamp"]) for item in x1["track"]}

        _bridge_release_epoch_prefix(
            segment_frames,
            segment_choices,
            status,
            states,
            wrists,
            selected_x1,
            timestamps,
            x2,
            StateAwareFusionConfig(),
        )
        self.assertEqual(status[10], "RELEASE_EPOCH_CONTINUITY_BRIDGE")
        self.assertEqual(status[11], "RELEASE_EPOCH_CONTINUITY_BRIDGE")
        self.assertEqual(status[12], "STRONG_DIRECT")

    def test_release_epoch_prefix_does_not_bridge_without_wrist_advantage(self):
        x1 = make_x1(frame_count=20, distractor=False)
        x2 = make_x2()
        candidates = build_candidates(x1)
        segment_frames = [10, 11, 12]
        segment_choices = [candidates[frame][0] for frame in segment_frames]
        status = {10: "REJECTED_UNCONFIRMED", 11: "REJECTED_UNCONFIRMED", 12: "STRONG_DIRECT"}
        states = _state_by_frame(x2, x1)
        wrists = {int(item["frame"]): tuple(item["wrist"]) for item in x2["human_ball_release"]["contact_state_sequence"]}
        selected_x1 = {int(item["frame_index"]): item for item in x1["track"]}
        timestamps = {int(item["frame_index"]): float(item["timestamp"]) for item in x1["track"]}

        _bridge_release_epoch_prefix(
            segment_frames, segment_choices, status, states, wrists, selected_x1, timestamps, x2, StateAwareFusionConfig()
        )
        self.assertEqual(status[10], "REJECTED_UNCONFIRMED")
        self.assertEqual(status[11], "REJECTED_UNCONFIRMED")

    def test_short_missing_flight_gap_interpolates_instead_of_wrong_x1_fallback(self):
        x1 = make_x1(frame_count=30, distractor=True)
        for frame in range(12, 24):
            bad = next(
                item for item in x1["diagnostics"][frame]["candidates"]
                if item["observation_id"] == f"f{frame}:bad"
            )
            x1["track"][frame].update({
                "observation_id": bad["observation_id"],
                "center_x_px": bad["center_x_px"],
                "center_y_px": bad["center_y_px"],
                "apparent_short_side_px": bad["short_side_px"],
                "raw_confidence": bad["raw_confidence"],
                "detector_score": bad["detector_score"],
                "sources": bad["sources"],
                "is_strong_anchor": False,
            })

        # Remove the true-ball candidate for one post-release frame. The beam
        # should carry MISSING here, then X3.6 should interpolate between the
        # confirmed true-ball observations on both sides instead of snapping
        # back to the wrong X1 distractor.
        gap_frame = 18
        x1["diagnostics"][gap_frame]["candidates"] = [
            item for item in x1["diagnostics"][gap_frame]["candidates"]
            if item["observation_id"] != f"f{gap_frame}:true"
        ]

        result = run_state_aware_offline_fusion(x1, make_x2())
        item = result["track"][gap_frame]
        self.assertEqual(item["observation_type"], "INTERPOLATED_X3_FLIGHT")
        self.assertEqual(item["selection_origin"], "X3_TEMPORAL_INTERPOLATION")
        self.assertEqual(item["override_confirmation"], "TEMPORAL_INTERPOLATED_FLIGHT_BRIDGE")
        self.assertLess(abs(float(item["center_x_px"]) - (100.0 + 5.0 * gap_frame)), 2.0)

        trusted = trusted_flight_from_x3(result, 11)
        self.assertNotIn(gap_frame, trusted.get("frames") or [])

    def test_trusted_flight_excludes_ambiguous(self):
        result = run_state_aware_offline_fusion(make_x1(distractor=False), make_x2())
        for item in result["track"]:
            if item["frame_index"] == 15:
                item["decision_status"] = "AMBIGUOUS"
        trusted = trusted_flight_from_x3(result, 11)
        self.assertEqual(trusted["status"], "AVAILABLE")
        self.assertNotIn(15, trusted["frames"])


if __name__ == "__main__":
    unittest.main()
