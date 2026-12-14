"""Run official TrackNetV3 with one extra raw-trajectory CSV on remaining public rallies."""

import csv
import io
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OFFICIAL = Path(r"local/data/public_data/official_baselines/TrackNetV3-master")
FIRST_FOUR = {("match_china2", "singles0"), ("match_yewtee", "singles0"),
              ("match_china", "doubles0"), ("match_clementi", "doubles0")}

cases = []
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        for name in sorted(n for n in archive.namelist() if "/player_hit/" in n and n.endswith(".csv")):
            prefix, filename = name.split("/player_hit/")
            stem = filename.removesuffix(".mp4_player_hit.csv")
            hits = sum(int(row["player_hit"]) > 0 for row in csv.DictReader(io.StringIO(
                archive.read(name).decode("utf-8-sig"))))
            if hits and (prefix.split("/")[1], stem) not in FIRST_FOUR:
                cases.append((prefix.split("/")[1], stem, hits))

assert len(cases) == 14, cases
for index, (match, stem, hits) in enumerate(cases, 1):
    output = ROOT / "tracknetv3_eval" / match
    video = output / f"{stem}.mp4"
    full = output / f"{stem}_ball.csv"
    raw = output / f"{stem}_raw_ball.csv"
    if full.exists() and raw.exists():
        print(f"{index}/14 {match}/{stem}: existing paired output", flush=True)
        continue
    assert video.exists(), video
    command = [sys.executable, str(OFFICIAL / "predict_both.py"),
               "--video_file", video.as_posix(),
               "--tracknet_file", str(OFFICIAL / "ckpts" / "TrackNet_best.pt"),
               "--inpaintnet_file", str(OFFICIAL / "ckpts" / "InpaintNet_best.pt"),
               "--batch_size", "4", "--large_video", "--save_dir", str(output)]
    log = output / f"{stem}_both.log"
    print(f"{index}/14 {match}/{stem}: {hits} public hit labels, running", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, cwd=OFFICIAL, stdout=stream, stderr=subprocess.STDOUT, check=True)
    assert full.exists() and raw.exists(), (full, raw)
    print(f"{index}/14 {match}/{stem}: complete", flush=True)
