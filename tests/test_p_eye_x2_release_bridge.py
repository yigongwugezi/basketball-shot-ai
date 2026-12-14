from __future__ import annotations

import unittest
import copy

from reference_v1.analysis import build_signals
from reference_v1.pose.reliability import build_analysis_pose
from scripts.run_p_eye_x2_release_bridge import (
    merge_product_pose_context,
    release_event_local_evidence,
    release_pose_candidates,
    release_shooting_side,
)


def fusion(frames: range, *, x: float = 10.0, y: float = 10.0) -> dict:
    return {
        "track": [
            {
                "frame_index": frame,
                "observation_type": "OBSERVED_MULTI_EYE",
                "center_x_px": x + frame,
                "center_y_px": y,
                "apparent_short_side_px": 10.0,
                "local_fusion_score": 0.8,
            }
            for frame in frames
        ]
    }


def signal(frame: int, *, side: str = "right", wrist: tuple[float, float] | None = None) -> dict:
    row = {
        "frame_index": frame,
        "left_release_wrist_point": None,
        "right_release_wrist_point": None,
        "left_release_arm_scale_px": float("nan"),
        "right_release_arm_scale_px": float("nan"),
    }
    if wrist is not None:
        row[f"{side}_release_wrist_point"] = list(wrist)
        row[f"{side}_release_arm_scale_px"] = 20.0
    return row


class ReleaseEventLocalEvidenceTest(unittest.TestCase):
    def test_short_wrong_person_return_does_not_discard_the_remaining_real_track(self):
        points=[[20.,10.+i*5] for i in range(17)]
        for i,p in {5:[10,10],6:[30,10],7:[8,30],8:[32,30],9:[6,48],10:[34,48],
                    11:[12,50],12:[28,50],13:[12,70],14:[28,70],15:[12,90],16:[28,90]}.items():
            points[i]=p
        good={'bbox':[0,0,40,100],'keypoints':points,'confidence':[.95]*17}
        wrong={**good,'bbox':[300,300,340,400],
               'keypoints':[[x+300,y+300] for x,y in points]}
        for bad_frames in [{4},{4,5,6},{4,10}]:
            rows=[{'frame_index':f,'raw_pose':copy.deepcopy(wrong if f in bad_frames else good)} for f in range(20)]
            before=copy.deepcopy(rows)
            result=build_analysis_pose(rows,smooth=False)
            self.assertEqual(rows,before)
            for f in set(range(20))-bad_frames:
                self.assertGreater(result[f]['analysis_pose']['confidence'][10],.8,(bad_frames,f))
            for f in bad_frames:
                self.assertNotEqual(result[f]['analysis_pose']['joint_status'][10],'observed')
                self.assertLess(result[f]['analysis_pose']['keypoints'][10][0],100)
        persistent=[{'frame_index':f,'raw_pose':copy.deepcopy(good if f<4 else wrong)} for f in range(20)]
        result=build_analysis_pose(persistent,smooth=False)
        self.assertTrue(all(row['analysis_pose']['confidence'][10]==0 for row in result[4:]))

    def test_product_context_fills_missing_or_wrong_person_without_overwriting_good_pose(self):
        product = {
            'keypoints': [{'x': 110+i, 'y': 20+i*5, 'confidence': .95} for i in range(17)],
            'bbox_xyxy': [100, 10, 150, 150], 'shooter_track_id': 1,
            'shooter_selection_confidence': .95, 'competing_person_count': 1,
        }
        good = {'bbox': [100, 10, 150, 150], 'confidence': [.9]*17, 'keypoints': [[0, 0]]*17}
        wrong = {**good, 'bbox': [400, 10, 450, 150]}
        original = [{'frame_index': 0, 'pose': None}, {'frame_index': 1, 'pose': wrong}, {'frame_index': 2, 'pose': good}]
        merged, count = merge_product_pose_context(original, [{'frame_index': i, 'pose': product} for i in range(3)])
        self.assertEqual(count, 2)
        self.assertEqual(merged[0]['pose']['keypoints'][0], [110, 20])
        self.assertEqual(merged[1]['pose']['bbox'], product['bbox_xyxy'])
        self.assertIs(merged[2]['pose'], good)
        self.assertIsNone(original[0]['pose'])
        for limit in [{'identity_break': True}, {'identity_ambiguous': True}, {'shooter_selection_confidence': .3}, {'shooter_track_id': None}]:
            rejected, count = merge_product_pose_context(original[:1], [{'frame_index': 0, 'pose': {**product, **limit}}])
            self.assertEqual(count, 0)
            self.assertIsNone(rejected[0]['pose'])

    def test_build_signals_keeps_release_wrist_when_hips_are_missing(self) -> None:
        confidence = [0.0] * 17
        for index in (6, 8, 10):
            confidence[index] = 0.9
        rows = [{
            "frame_index": 0,
            "time_seconds": 0.0,
            "analysis_pose": {
                "keypoints": [[float(index), float(index)] for index in range(17)],
                "confidence": confidence,
                "bbox": [0.0, 0.0, 100.0, 100.0],
            },
        }]

        signals, _ = build_signals(rows, 100, 100, pose_key="analysis_pose")

        self.assertFalse(signals[0]["pose_found"])
        self.assertEqual(signals[0]["right_release_wrist_point"], [10.0, 10.0])

    def test_local_arm_selects_side_without_full_body_pose(self) -> None:
        rows = []
        for frame in range(3):
            confidence = [0.0] * 17
            for index in (5, 7, 9):
                confidence[index] = 0.9
            keypoints = [[float(index), float(index)] for index in range(17)]
            keypoints[9][1] -= frame * 3.0
            rows.append({
                "frame_index": frame,
                "time_seconds": frame / 30.0,
                "analysis_pose": {
                    "keypoints": keypoints,
                    "confidence": confidence,
                    "bbox": [0.0, 0.0, 100.0, 100.0],
                },
            })

        signals, fallback = build_signals(rows, 100, 100, pose_key="analysis_pose")

        self.assertEqual(release_shooting_side(signals, fusion(range(3), x=-1.0, y=9.0), fallback), "left")

    def test_low_full_clip_coverage_with_local_evidence_is_available(self) -> None:
        signals = [signal(frame) for frame in range(100)]
        for frame in range(40, 45):
            signals[frame] = signal(frame, wrist=(10.0 + frame, 10.0))

        evidence = release_event_local_evidence(signals, fusion(range(40, 45)), "right", 42)

        self.assertEqual(evidence["status"], "AVAILABLE")
        self.assertEqual(evidence["qualified_consecutive_evidence_frames"], 5)

    def test_subject_leaving_frame_after_release_does_not_reduce_local_evidence(self) -> None:
        signals = [signal(frame) for frame in range(120)]
        for frame in range(18, 24):
            signals[frame] = signal(frame, wrist=(10.0 + frame, 10.0))

        evidence = release_event_local_evidence(signals, fusion(range(18, 24)), "right", 21)

        self.assertEqual(evidence["status"], "AVAILABLE")

    def test_hard_wrist_discontinuity_does_not_bridge_a_cut(self) -> None:
        signals = [
            signal(10, wrist=(20.0, 10.0)),
            signal(11, wrist=(21.0, 10.0)),
            signal(12, wrist=(200.0, 200.0)),
            signal(13, wrist=(201.0, 200.0)),
        ]

        evidence = release_event_local_evidence(signals, fusion(range(10, 14)), "right", 1)

        self.assertEqual(evidence["status"], "INSUFFICIENT_DATA")
        self.assertEqual(evidence["maximum_consecutive_evidence_frames"], 2)

    def test_opposite_wrist_does_not_qualify_the_target_side(self) -> None:
        signals = [signal(frame, side="left", wrist=(10.0 + frame, 10.0)) for frame in range(5)]

        evidence = release_event_local_evidence(signals, fusion(range(5)), "right", 2)

        self.assertEqual(evidence["status"], "INSUFFICIENT_DATA")

    def test_separated_pose_peaks_keep_distinct_ball_hand_events(self) -> None:
        signals = [signal(frame) for frame in range(80)]
        for frame, row in enumerate(signals):
            row.update({
                "right_release_arm_angle": 20.0,
                "right_release_wrist_height": 0.0,
                "left_release_arm_angle": float("nan"),
                "left_release_wrist_height": float("nan"),
            })
        for start in (20, 55):
            for frame in range(start, start + 3):
                signals[frame] = {
                    **signals[frame],
                    **signal(frame, wrist=(10.0 + frame, 10.0)),
                    "right_release_arm_angle": 90.0 + (frame == start + 1) * 30.0,
                    "right_release_wrist_height": 1.0 + (frame == start + 1),
                    "left_release_arm_angle": float("nan"),
                    "left_release_wrist_height": float("nan"),
                }
        payload = {"track": [
            *fusion(range(20, 23))["track"],
            *fusion(range(55, 58))["track"],
        ]}

        candidates = release_pose_candidates(signals, payload, 30.0, "right")

        self.assertEqual(
            {tuple(item["local_evidence"]["qualified_frame_range"]) for item in candidates},
            {(20, 22), (55, 57)},
        )


if __name__ == "__main__":
    unittest.main()
