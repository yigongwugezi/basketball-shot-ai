from scripts.run_p_eye_v6_goal_reanchor_ablation import first_goal_conflict, flight_intent


def item(frame, x, y, diameter=10.0):
    return {"frame_index": frame, "center_x_px": x, "center_y_px": y,
            "apparent_short_side_px": diameter, "observation_type": "OBSERVED_MULTI_EYE"}


def test_goal_conflict_ignores_late_post_flight_motion():
    identity = {"track": [item(frame, 80 - frame, 50) for frame in range(50, 55)]
                          + [item(frame, frame, 50) for frame in range(91, 95)]}

    assert first_goal_conflict(identity, release=50, hoop_xyxy=[0, 40, 10, 50]) is None


def test_goal_conflict_detects_sustained_early_retreat():
    identity = {"track": [item(50, 20, 50), item(51, 23, 50), item(52, 26, 50)]}

    assert first_goal_conflict(identity, release=50, hoop_xyxy=[0, 40, 10, 50]) == 51


def test_flight_intent_requires_goal_directed_rising_motion():
    toward = {"track": [item(frame, 100 - 8 * (frame - 10), 200 - 5 * (frame - 10))
                        for frame in range(10, 16)]}
    away = {"track": [item(frame, 100 + 8 * (frame - 10), 200 + 2 * (frame - 10))
                      for frame in range(10, 16)]}
    hoop = [40, 80, 60, 100]

    assert flight_intent(toward, 10, hoop)["status"] == "SUPPORTED"
    assert flight_intent(away, 10, hoop)["status"] == "WITHHELD"
