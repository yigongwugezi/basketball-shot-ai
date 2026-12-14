from scripts.train_p_eye_identity_scorer_v0 import FEATURE_NAMES, feature_vector, metrics, nearest_motion


def candidate(candidate_id, x, score=0.5):
    return {
        "observation_id": candidate_id,
        "center_x_px": x,
        "center_y_px": 10,
        "short_side_px": 10,
        "raw_confidence": score,
        "detector_score": score,
        "forward_support": 0.8,
        "backward_support": 0.7,
        "sources": ["detector"],
    }


def test_generic_feature_vector_and_ranking_metrics():
    current = [candidate("f1:c0", 20, 0.9), candidate("f1:c1", 40, 0.2)]
    previous = [candidate("f0:c0", 15)]
    following = [candidate("f2:c0", 25)]
    values = feature_vector(current[0], current, previous, following)
    assert len(values) == len(FEATURE_NAMES)
    assert nearest_motion(current[0], previous) == 0.5
    assert values[8] == 0.0
    assert metrics([1, 2, 5]) == {
        "frames": 3,
        "rank_at_1": 1,
        "rank_at_3": 2,
        "rank_at_5": 3,
        "mean_reciprocal_rank": 0.566667,
        "mean_rank": 2.666667,
    }
