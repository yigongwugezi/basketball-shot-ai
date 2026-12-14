from scripts.run_p_eye_v7_conservative_arbitration_ablation import (
    direct_goal_contact,
    preserve_baseline,
    semantic_rim_box,
)


def test_preserves_only_independently_qualified_a2_baseline():
    assert preserve_baseline(
        v6_status="WITHHELD_A2_FINAL_GATE",
        a2_status="AVAILABLE",
        gate={"status": "AVAILABLE"},
        intent={"status": "SUPPORTED"},
    )


def test_never_overrides_successful_recovery_or_weak_baseline():
    assert not preserve_baseline(
        v6_status="V6_APPLIED",
        a2_status="AVAILABLE",
        gate={"status": "AVAILABLE"},
        intent={"status": "SUPPORTED"},
    )


def test_goal_contact_requires_direct_post_release_box_intersection():
    identity = {"track": [
        {"frame_index": 9, "observation_type": "OBSERVED_MULTI_EYE", "bbox_xyxy": [8, 8, 12, 12]},
        {"frame_index": 11, "observation_type": "AMBIGUOUS", "bbox_xyxy": [8, 8, 12, 12]},
        {"frame_index": 12, "observation_type": "OBSERVED_SINGLE_EYE", "bbox_xyxy": [20, 20, 24, 24]},
        {"frame_index": 13, "observation_type": "OBSERVED_MULTI_EYE", "bbox_xyxy": [9, 9, 13, 13]},
    ]}
    assert direct_goal_contact(identity, 10, [10, 10, 16, 16]) == 13
    assert not preserve_baseline(
        v6_status="WITHHELD_A2_FINAL_GATE",
        a2_status="AVAILABLE",
        gate={"status": "AVAILABLE"},
        intent={"status": "WITHHELD"},
    )
    assert not preserve_baseline(
        v6_status="WITHHELD_A2_FINAL_GATE",
        a2_status="WITHHELD",
        gate={"status": "AVAILABLE"},
        intent={"status": "SUPPORTED"},
    )


def test_semantic_rim_must_attach_to_hoop_and_backboard_in_two_samples():
    sample = {
        "selected": {"xyxy": [10, 10, 30, 30]},
        "top_proposals": [
            {"query": "a basketball backboard", "confidence": 0.9, "xyxy": [5, 5, 25, 25]},
            {"query": "a basketball rim", "confidence": 0.8, "xyxy": [18, 18, 28, 24]},
            {"query": "a basketball rim", "confidence": 0.99, "xyxy": [60, 60, 70, 70]},
        ],
    }
    assert semantic_rim_box({"samples": [sample, sample]}) == [18, 18, 28, 24]
