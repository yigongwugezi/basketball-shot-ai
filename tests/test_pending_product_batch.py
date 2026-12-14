import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.run_pending_product_batch import baseline_needs_research, filter_selection, report_is_current


class PendingProductBatchTest(unittest.TestCase):
    def test_selection_manifest_keeps_only_requested_videos(self) -> None:
        with TemporaryDirectory() as directory:
            selection = Path(directory) / "selection.json"
            selection.write_text(json.dumps({"videos": [{"file": "b.mp4"}]}), encoding="utf-8")
            videos = [{"file": "a.mp4"}, {"file": "b.mp4"}, {"file": "c.mp4"}]

            self.assertEqual(filter_selection(videos, selection), [{"file": "b.mp4"}])

    def test_unverified_release_from_old_gate_is_rerun(self) -> None:
        with TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            report.write_text(json.dumps({"release_fusion": {
                "status": "ok",
                "risk_flags": ["release_event_unverified"],
            }, "analysis_provenance": {"action_measurement_version": "old"}}), encoding="utf-8")
            self.assertFalse(report_is_current(report))
            report.write_text(json.dumps({"release_fusion": {
                "status": "insufficient_data",
                "risk_flags": ["release_event_unverified"],
            }, "analysis_provenance": {"action_measurement_version": "single-shot-action-2026-09-30.1"}}), encoding="utf-8")
            self.assertTrue(report_is_current(report))

    def test_research_run_rejects_fallback_and_selects_insufficient_baseline(self) -> None:
        with TemporaryDirectory() as directory:
            reports = Path(directory)
            report = reports / "shot.json"
            report.write_text(json.dumps({
                "release_fusion": {"status": "insufficient_data", "risk_flags": []},
                "release_measurement": {"status": "INSUFFICIENT_DATA"},
                "analysis_provenance": {
                    "action_measurement_version": "single-shot-action-2026-09-30.1",
                    "research_eye_requested": True,
                    "research_eye_status": "ERROR_FALLBACK_TO_LEGACY_EYE",
                },
            }), encoding="utf-8")
            self.assertTrue(baseline_needs_research(reports, "shot.mp4"))
            self.assertFalse(report_is_current(report, require_research_eye=True))
            payload = json.loads(report.read_text(encoding="utf-8"))
            payload["analysis_provenance"]["research_eye_status"] = "V3_DECODER_WITHHELD"
            report.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(report_is_current(report, require_research_eye=True))


if __name__ == "__main__":
    unittest.main()
