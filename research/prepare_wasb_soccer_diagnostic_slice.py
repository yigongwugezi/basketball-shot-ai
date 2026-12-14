"""Prepare a small, public ID-5 slice for qualitative WASB error inspection."""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


SOURCE = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/soccer")
START, END = map(int, sys.argv[1:3]) if len(sys.argv) == 3 else (450, 600)
TARGET = SOURCE.parents[1] / f"diagnostic_id5_{START}_{END - 1}"


def main():
    assert not TARGET.exists(), f"诊断目录已存在：{TARGET}"
    frames = [SOURCE / "frames" / "ID-5" / f"{i:05d}.png" for i in range(START, END)]
    assert all(p.is_file() for p in frames)
    output_frames = TARGET / "frames" / "ID-5"
    output_frames.mkdir(parents=True)
    for i, source in enumerate(frames):
        os.link(source, output_frames / f"{i:05d}.png")

    tree = ET.parse(SOURCE / "annos" / "ID-5.xml")
    for track in tree.getroot().iter("track"):
        for point in list(track):
            if point.tag != "points":
                continue
            frame = int(point.attrib["frame"])
            if START <= frame < END:
                point.attrib["frame"] = str(frame - START)
            else:
                track.remove(point)
    output_annos = TARGET / "annos"
    output_annos.mkdir()
    tree.write(output_annos / "ID-5.xml", encoding="utf-8")
    visible = sum(
        point.attrib.get("occluded") == "0"
        and point.attrib.get("outside") == "0"
        and any(tag.attrib.get("name") == "used_in_game" and tag.text == "1" for tag in point)
        for point in tree.getroot().iter("points")
    )
    assert len(list(output_frames.glob("*.png"))) == END - START and visible > 0
    print(f"Prepared {END - START} original public frames, {visible} visible ball labels: {TARGET}")


if __name__ == "__main__":
    main()
