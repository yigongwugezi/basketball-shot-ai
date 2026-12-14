from scripts.run_p_eye_fresh_v5_flight_lifecycle import _direct_tracker_agreement, _visibility_loss_seed
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import recoverable_visibility_blink


def test_direct_tracker_agreement_reads_additive_candidate_evidence():
    item = {
        "evidence": [
            {"source": "detector", "role": "direct_observation"},
            {"source": "tapnext_auto_anchor", "role": "additive_candidate_correspondence", "agreement": 0.81},
        ]
    }

    assert _direct_tracker_agreement(item) == 0.81


def test_direct_tracker_agreement_does_not_treat_other_evidence_as_correspondence():
    assert _direct_tracker_agreement({"evidence": [{"role": "direct_observation", "agreement": 0.99}]}) is None


def test_pre_release_visibility_blink_uses_recent_direct_history():
    chosen = {
        frame: {"frame_index": frame, "center_x_px": frame * 2.0, "center_y_px": 100.0 - frame,
                "observation_type": "OBSERVED_MULTI_EYE"}
        for frame in range(20, 35)
    }

    seed = _visibility_loss_seed(chosen, phase_start=42, first_lost=35)

    assert [row[0] for row in seed] == list(range(25, 35))


def test_post_release_visibility_loss_keeps_phase_local_seed():
    chosen = {
        frame: {"frame_index": frame, "center_x_px": frame * 2.0, "center_y_px": 100.0 - frame,
                "observation_type": "OBSERVED_MULTI_EYE"}
        for frame in range(20, 51)
    }

    seed = _visibility_loss_seed(chosen, phase_start=42, first_lost=51)

    assert [row[0] for row in seed] == list(range(34, 51))


def test_only_short_tracker_visibility_blinks_are_recoverable():
    trace = {10: {"visible": False}, 11: {"visible": False}, 12: {"visible": True}}

    assert recoverable_visibility_blink(trace, 10)
    assert recoverable_visibility_blink(trace, 11)
    assert not recoverable_visibility_blink({10: {"visible": False}, 13: {"visible": True}}, 10)
