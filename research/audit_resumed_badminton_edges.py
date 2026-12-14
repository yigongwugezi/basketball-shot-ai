"""Check source MP4 to PNG equality around resumed public clip boundaries."""

from pathlib import Path

import cv2
import numpy as np


root = Path("local/research/WASB_BADMINTON_DEV_20261003/datasets/badminton/match7")
for clip, indices in {"2_14_15": (0, 464, 465, 491, 493),
                      "3_08_05": (0, 31, 32, 453)}.items():
    video = cv2.VideoCapture(str(root / "video" / f"{clip}.mp4"))
    assert video.isOpened()
    for i in indices:
        assert video.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, raw = video.read()
        png = cv2.imread(str(root / "frame" / clip / f"{i:05d}.png"))
        assert ok and png is not None and np.array_equal(raw, png), (clip, i)
    video.release()
    print(clip, "matched indices", indices)
