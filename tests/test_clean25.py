from pathlib import Path

import json

from backend.clean25 import (
    clamp_clip,
    historical_hash_index,
    main_videos,
    select_up_to_per_source,
    sha256_file,
    temporal_nms,
    videos_in_source_folder,
)
from scripts.mine_shot_candidates import DEFAULT_CONFIG


def test_source_order_main_video_and_sha(tmp_path: Path):
    first, second = tmp_path / "b", tmp_path / "A"
    first.mkdir(); second.mkdir()
    (first / "small.mp4").write_bytes(b"x")
    (first / "main.mkv").write_bytes(b"xyz")
    (second / "only.avi").write_bytes(b"abc")
    assert [path.parent.name for path in main_videos(tmp_path)] == ["A", "b"]
    assert main_videos(tmp_path)[1].name == "main.mkv"
    assert sha256_file(first / "small.mp4") == "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    assert [path.name for path in videos_in_source_folder(main_videos(tmp_path)[1])] == ["main.mkv", "small.mp4"]


def test_temporal_nms_and_ordering():
    rows = [{"time_seconds": time, "score": score} for time, score in [(5, .7), (1, .6), (2, .9), (8, .4)]]
    assert temporal_nms(rows, .5, 2.2) == [rows[2], rows[0]]


def test_clip_boundary_clamp():
    assert clamp_clip(10, 100, 10, 1.4, 2.3) == (0, 33)
    assert clamp_clip(95, 100, 10, 1.4, 2.3) == (81, 99)


def test_per_source_max_helper():
    rows = [{"parent_source_id": source} for source in ["A", "A", "A", "B", "A", "A"]]
    assert [row["parent_source_id"] for row in select_up_to_per_source(rows, 4)] == ["A", "A", "A", "B", "A"]


def test_historical_overlap_index(tmp_path: Path):
    digest = "a" * 64
    manifest = tmp_path / "canonical_manifest.json"
    manifest.write_text(json.dumps({"parent_source_video_sha256": digest}), encoding="utf-8")
    assert historical_hash_index(tmp_path)[digest] == [str(manifest)]


def test_frozen_config_serialization_and_role_partition():
    assert json.loads(json.dumps(DEFAULT_CONFIG, sort_keys=True)) == DEFAULT_CONFIG
    sources = [{"source_id": "A", "fresh_candidate": False}, {"source_id": "B", "fresh_candidate": True}]
    burned = [row["source_id"] for row in sources if not row["fresh_candidate"]]
    fresh = [row["source_id"] for row in sources if row["fresh_candidate"]]
    assert burned == ["A"] and fresh == ["B"] and set(burned).isdisjoint(fresh)
