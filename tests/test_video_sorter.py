import json
import tempfile
import unittest
from pathlib import Path

from scripts import video_sorter


class VideoSorterTest(unittest.TestCase):
    def test_classify_moves_video_and_records_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_root = root / "raw"
            source_root.mkdir()
            source = source_root / "shot.mp4"
            source.write_bytes(b"video")
            library = root / "library"
            old_sources, old_library = video_sorter.SOURCE_ROOTS, video_sorter.LIBRARY_ROOT
            try:
                video_sorter.SOURCE_ROOTS = (source_root,)
                video_sorter.LIBRARY_ROOT = library
                item = video_sorter.scan()[0]
                result = video_sorter.classify(
                    video_sorter.Action(item_id=str(item["id"]), category="useful_long")
                )
            finally:
                video_sorter.SOURCE_ROOTS, video_sorter.LIBRARY_ROOT = old_sources, old_library

            self.assertFalse(source.exists())
            self.assertEqual(Path(result["destination"]).read_bytes(), b"video")
            entry = json.loads((library / "操作记录.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(entry["source"], str(source))


if __name__ == "__main__":
    unittest.main()
