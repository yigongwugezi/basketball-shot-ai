from scripts.run_p_eye_v5_owlv2_hoop_ablation import semantic_structure, select_consistent_locus


def proposal(query, confidence, xyxy):
    return {"query": query, "confidence": confidence, "xyxy": xyxy}


def test_semantic_parts_can_outvote_a_higher_confidence_false_hoop():
    false = proposal("a basketball hoop", 0.45, [10, 100, 40, 130])
    true = proposal("a basketball hoop", 0.35, [500, 100, 540, 120])
    parts = [
        proposal("a basketball backboard", 0.70, [480, 50, 550, 115]),
        proposal("a basketball rim", 0.30, [505, 105, 535, 120]),
    ]
    radius = 100.0
    for row in (false, true):
        row.update(semantic_structure(row, [false, true, *parts], radius))
    selected = select_consistent_locus([[false, true]], radius)[0]
    assert selected is true
    assert true["has_backboard_relation"] is True
    assert false["has_backboard_relation"] is False


def test_semantic_structure_does_not_invent_a_goal_part():
    hoop = proposal("a basketball hoop", 0.8, [10, 10, 30, 30])
    hoop.update(semantic_structure(hoop, [hoop], 100.0))
    assert hoop["rim_support"] == 0.0
    assert hoop["backboard_support"] == 0.0
    assert hoop["has_backboard_relation"] is False
