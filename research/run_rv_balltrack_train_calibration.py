"""Run the released BallTrack checkpoint on three public train clips."""

from pathlib import Path

from research import probe_rv_balltrack_on_blurball as streaming
from research import run_rv_author_balltrack_five as runner


ROOT = Path("local/workspace/research_tmp/racketvision_train_probe")


class SmallBatchInferencer(streaming.StreamingInferencer):
    def __init__(self, *args, **kwargs):
        kwargs["batchsize"] = 1
        super().__init__(*args, **kwargs)


runner.BallInferencer = SmallBatchInferencer
runner.VIDEOS = ROOT / "badminton/videos"
runner.WASB_FRAMES = ROOT / "no_existing_frames"
runner.OUT = ROOT / "balltrack"
runner.CLIPS = ("match2_000", "match3_000", "match4_000")

if __name__ == "__main__":
    runner.main()
