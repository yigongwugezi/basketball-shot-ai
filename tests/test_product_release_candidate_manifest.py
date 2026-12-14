import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_product_release_candidates import fresh_cases


class FreshManifestMappingTests(unittest.TestCase):
    def test_case_number_resolves_frozen_candidate_id(self):
        with tempfile.TemporaryDirectory() as root:
            clips = []
            for name in ("FRESH_V3_S01_C002.mp4", "FRESH_V3_S01_C006.mp4"):
                clip = Path(root) / name
                clip.write_bytes(name.encode())
                clips.append(clip)
            labels = {"cases": [{"case": 1, "release_frame": None},
                                {"case": 2, "release_frame": 36}]}
            frozen = {"source_unit": "source-a", "cases": [
                {"case": index, "candidate_id": clip.stem, "clip_path": str(clip),
                 "clip_sha256": hashlib.sha256(clip.read_bytes()).hexdigest()}
                for index, clip in enumerate(clips, 1)
            ]}
            rows = fresh_cases(labels, frozen)
            self.assertEqual([row["clip"].name for row in rows],
                             ["FRESH_V3_S01_C002.mp4", "FRESH_V3_S01_C006.mp4"])
            frozen["cases"][0]["clip_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fresh_cases(labels, frozen)


if __name__ == "__main__":
    unittest.main()
