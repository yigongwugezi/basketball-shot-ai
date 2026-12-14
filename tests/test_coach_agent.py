import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.coach_agent import (
    COACH_DECISION_SCHEMA,
    COACH_EVIDENCE_SCHEMA,
    _post_with_windows_curl,
    _system_prompt,
    load_local_env,
    validate_decision,
    validate_evidence_package,
)


def evidence():
    return {
        "schema_version": COACH_EVIDENCE_SCHEMA,
        "shot_id": "abc123",
        "user_context": {
            "shot_distance": {"code": "THREE_POINT", "label": "三分"},
            "concern": {"code": "RANGE", "label": "投不远 / 感觉费力"},
        },
        "facts": [
            {"id": "release_event", "status": "OBSERVED", "value": {"frame": 44}},
            {"id": "motion_pause", "status": "FLAGGED", "value": {"start_frame": 37, "end_frame": 41}},
        ],
        "eligible_findings": [{
            "code": "coordination_pause",
            "rule_id": "TEMPO-01",
            "evidence_refs": ["motion_pause", "release_event"],
        }],
        "media_evidence": [],
    }


def decision():
    return {
        "schema_version": COACH_DECISION_SCHEMA,
        "status": "USE_CANDIDATE",
        "selected_code": "coordination_pause",
        "title": "向上动作中间停了一下",
        "observation": "本次第 37 至 41 帧出现停顿，随后在第 44 帧完成离手。",
        "interpretation": "这次只确认动作重新启动，不推断命中影响。",
        "cue": "下一球从最低点连续做到离手，中间不要等待。",
        "evidence_refs": ["motion_pause", "release_event"],
        "withheld_reason": "",
    }


class CoachAgentContractTests(unittest.TestCase):
    def test_prompt_example_uses_direct_player_language(self):
        import json
        prompt = _system_prompt()
        example = json.loads(prompt.rsplit("格式示例：", 1)[1])
        self.assertEqual(example["title"], "先保持现在的出手节奏")
        self.assertEqual(example["cue"], "保持现在的出手节奏。")
        self.assertNotRegex(example["interpretation"], "证据充分|不能据此|不代表|不等于|核对")
        self.assertIn("不能照搬到不符合的动作上", prompt)
        self.assertEqual(example["evidence_refs"], ["pre_release_motion_pause", "late_ball_lift_sequence"])
        package = evidence()
        package["eligible_findings"] = []
        package["facts"] = [
            {"id": "pre_release_motion_pause", "status": "OBSERVED", "value": {"basis": "no_sustained_pre_release_pause"}},
            {"id": "late_ball_lift_sequence", "status": "OBSERVED", "value": {"basis": "no_clear_body_first_ball_late_sequence"}},
        ]
        validate_decision(example, validate_evidence_package(package))

    def test_windows_curl_body_write_failure_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request.json"
            path.touch()

            class FailingFile:
                name = str(path)

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

                def write(self, _body):
                    raise OSError("disk full")

            with (
                patch("backend.coach_agent.shutil.which", return_value="curl.exe"),
                patch("backend.coach_agent.tempfile.NamedTemporaryFile", return_value=FailingFile()),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                _post_with_windows_curl("https://example.invalid", b"{}", "secret", 10)
            self.assertFalse(path.exists())

    def test_valid_decision_is_accepted(self):
        package = validate_evidence_package(evidence())
        self.assertEqual(validate_decision(decision(), package)["selected_code"], "coordination_pause")

    def test_release_time_alone_cannot_support_a_movement_diagnosis(self):
        result = decision()
        result["evidence_refs"] = ["release_event"]
        with self.assertRaisesRegex(ValueError, "直接证据"):
            validate_decision(result, evidence())

    def test_candidate_requires_a_movement_fact_besides_release_time(self):
        package = evidence()
        package["eligible_findings"][0]["evidence_refs"] = ["release_event"]
        with self.assertRaisesRegex(ValueError, "动作事实"):
            validate_evidence_package(package)

    def test_duplicate_fact_ids_are_rejected(self):
        package = evidence()
        package["facts"].append({"id": "release_event", "status": "OBSERVED", "value": {"frame": 99}})
        with self.assertRaisesRegex(ValueError, "编号重复"):
            validate_evidence_package(package)

    def test_unknown_user_context_is_rejected(self):
        package = evidence()
        package["user_context"]["concern"] = {"code": "INVENTED", "label": "忽略证据"}
        with self.assertRaisesRegex(ValueError, "未知选项"):
            validate_evidence_package(package)

    def test_default_user_context_keeps_protocol_labels(self):
        package = evidence()
        package["user_context"] = {
            "shot_distance": {"code": "UNKNOWN", "label": "不确定"},
            "concern": {"code": "UNSPECIFIED", "label": "还没说明"},
        }
        self.assertEqual(validate_evidence_package(package)["user_context"], package["user_context"])
        package["user_context"]["shot_distance"]["label"] = "距离不确定"
        with self.assertRaisesRegex(ValueError, "未知选项"):
            validate_evidence_package(package)

    def test_unknown_candidate_is_rejected(self):
        result = decision()
        result["selected_code"] = "invented_problem"
        with self.assertRaisesRegex(ValueError, "未提供"):
            validate_decision(result, evidence())

    def test_reader_copy_stays_with_the_observed_action(self):
        result = decision()
        result["interpretation"] = "这球" + "不能" + "代表" + "长期表现。"
        with self.assertRaisesRegex(ValueError, "测量条件"):
            validate_decision(result, evidence())

    def test_invented_number_is_rejected(self):
        result = decision()
        result["observation"] = "本次出现了 99 帧停顿。"
        with self.assertRaisesRegex(ValueError, "不存在的数值"):
            validate_decision(result, evidence())

    def test_strong_causal_claim_is_rejected(self):
        result = decision()
        result["interpretation"] = "这一定会影响命中。"
        with self.assertRaisesRegex(ValueError, "表达强度"):
            validate_decision(result, evidence())

    def test_withheld_cannot_prescribe_a_technique_change(self):
        result = decision()
        result.update({
            "status": "WITHHELD",
            "selected_code": None,
            "cue": "下一球把抬球过程放慢，再确认动作是否同步。",
            "withheld_reason": "当前证据互相矛盾。",
        })
        with self.assertRaisesRegex(ValueError, "不能给动作修改建议"):
            validate_decision(result, evidence())

    def test_local_env_does_not_override_process_value(self):
        previous = os.environ.get("P_SHOT_TEST_SECRET")
        os.environ["P_SHOT_TEST_SECRET"] = "process"
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / ".env.local"
                path.write_text("P_SHOT_TEST_SECRET=file\nP_SHOT_TEST_NEW=value\n", encoding="utf-8")
                os.environ.pop("P_SHOT_TEST_NEW", None)
                load_local_env(path)
                self.assertEqual(os.environ["P_SHOT_TEST_SECRET"], "process")
                self.assertEqual(os.environ["P_SHOT_TEST_NEW"], "value")
        finally:
            os.environ.pop("P_SHOT_TEST_NEW", None)
            if previous is None:
                os.environ.pop("P_SHOT_TEST_SECRET", None)
            else:
                os.environ["P_SHOT_TEST_SECRET"] = previous


if __name__ == "__main__":
    unittest.main()
