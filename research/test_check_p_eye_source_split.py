import unittest

from research.check_p_eye_source_split import check


class SourceSplitCheckTest(unittest.TestCase):
    def test_same_parent_across_train_test_is_blocked(self):
        rows = [
            dict(case_id="a", split="train", parent_video_id="source", session_id="one", shooter_id="one"),
            dict(case_id="b", split="test", parent_video_id="source", session_id="two", shooter_id="two"),
        ]
        self.assertTrue(any("parent_video_id" in problem for problem in check(rows)))

    def test_distinct_groups_pass(self):
        rows = [
            dict(case_id="a", split="train", parent_video_id="one", session_id="one", shooter_id="one"),
            dict(case_id="b", split="test", parent_video_id="two", session_id="two", shooter_id="two"),
        ]
        self.assertEqual(check(rows), [])


if __name__ == "__main__":
    unittest.main()
