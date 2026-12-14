from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import mine_shot_candidates as miner


@pytest.fixture
def source(tmp_path):
    original = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(original), cv2.VideoWriter_fourcc(*"FFV1"), 12, (64,48))
    assert writer.isOpened()
    for n in range(12):
        writer.write(np.full((48,64,3), 12 + n*16, np.uint8))
    writer.release()
    return dict(source_id="S", absolute_path=str(original), fps=12, frame_count=12,
                width_px=64, height_px=48, sha256="fixture")


def ordinal(frame):
    return round((float(frame.mean())-12)/16)


def clip_ordinals(path):
    frames=[]
    with miner.video_capture(path) as video:
        while True:
            ok,frame=video.read()
            if not ok:
                break
            frames.append(ordinal(frame))
    return frames


def simulate_seek_offset(monkeypatch, source):
    # The two Bilibili sources that exposed this regression seek one frame late.
    real_capture = miner.video_capture

    class LateSeek:
        def __init__(self, cap):
            self.cap = cap

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def set(self, prop, value):
            assert prop == cv2.CAP_PROP_POS_FRAMES
            return self.cap.set(prop, value+1)

    @contextmanager
    def wrapped(path):
        with real_capture(path) as cap:
            yield LateSeek(cap) if Path(path) == Path(source["absolute_path"]) else cap
    monkeypatch.setattr(miner, "video_capture", wrapped)


@pytest.mark.parametrize("legacy", [False,True])
def test_mined_candidates_keep_clock_when_materialized(source, tmp_path, monkeypatch, legacy):
    simulate_seek_offset(monkeypatch,source)
    config = dict(miner.DEFAULT_CONFIG, thresholds={"pose_confidence":.25,"proposal_score":0},
                  clip_pre_seconds=0, clip_post_seconds=0, refractory_interval_seconds=0)
    if legacy:
        config.pop("frame_access")
        config["algorithm_version"]="CLEAN25_SHOT_MINER_V0.1"
    observed=[]

    def predict(frame, **kwargs):
        observed.append(ordinal(frame))
        return [SimpleNamespace(boxes=None)]

    candidates, summary = miner.mine(source,config,SimpleNamespace(predict=predict))
    assert summary["sampled_frames"] == 4
    assert observed == ([1,4,7,10] if legacy else [0,3,6,9])
    assert [("frame_access" in c) for c in candidates] == [not legacy]*4
    miner.write_clips(source,candidates,tmp_path/"clips")
    assert [clip_ordinals(c["clip_path"]) for c in candidates] == [[n] for n in observed]


def window(name,start,end):
    return dict(candidate_id=name,clip_start_frame=start,clip_end_frame=end,frame_access=miner.SEQUENTIAL)


def test_unsorted_overlapping_windows_with_shared_boundary(source,tmp_path,monkeypatch):
    simulate_seek_offset(monkeypatch,source)
    candidates=[window("b",4,9),window("last",9,11),window("a",0,5),window("one",4,4)]
    miner.write_clips(source,candidates,tmp_path/"clips")
    for c in candidates:
        assert clip_ordinals(c["clip_path"]) == list(range(c["clip_start_frame"],c["clip_end_frame"]+1))


def test_short_source_preserves_previous_file_and_rejects_batch(source,tmp_path):
    target=tmp_path/"clips"
    target.mkdir()
    previous=target/"a.mp4"
    previous.write_bytes(b"existing file")
    candidates=[window("a",1,4),window("b",10,20)]
    with pytest.raises(OSError,match="Unexpected end"):
        miner.write_clips(source,candidates,target)
    assert previous.read_bytes()==b"existing file"
    assert list(target.iterdir())==[previous]
    assert all("clip_path" not in c for c in candidates)
