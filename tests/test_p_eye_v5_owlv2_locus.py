from scripts.run_p_eye_v5_owlv2_hoop_ablation import select_consistent_locus


def test_consistent_locus_rejects_one_frame_large_box():
    def small(confidence, x=10):
        return {"confidence": confidence, "xyxy": [x, 10, x + 20, 20]}

    large = {"confidence": 0.7, "xyxy": [5, 5, 105, 105]}
    selected = select_consistent_locus([[small(0.8)], [small(0.8, 11)], [small(0.4, 12), large]], 100)
    assert [row["xyxy"] for row in selected] == [
        small(0.8)["xyxy"], small(0.8, 11)["xyxy"], small(0.4, 12)["xyxy"]
    ]
