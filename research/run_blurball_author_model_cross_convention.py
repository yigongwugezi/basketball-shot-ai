"""Run two released WASB weights on the four public BlurBall test games."""

import csv
import io
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2


ROOT = Path(r"local/data/public_data/downloads/blurball_public_audit_20260928")
WORK = ROOT / "eval_workspace"
AUTHOR = ROOT / "blurball-main"
PYTHON = Path(r"local/data/envs/product-gpu-eval/Scripts/python.exe")
DEADLINE = datetime(2026, 9, 27, 21, 0, 3, tzinfo=timezone.utc)
MODELS = ("wasb_endpoint_best", "wasb_midpoint_best")


def seconds_left():
    return (DEADLINE - datetime.now(timezone.utc)).total_seconds()


def extract_game(game, archive):
    for video in sorted((ROOT / "test_videos" / game).glob("*.mp4")):
        clip = video.stem
        data = archive.read(f"all_csv_annotations/{game}_csv_{clip}.csv")
        labels = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        folder = WORK / game / "frames" / clip
        folder.mkdir(parents=True, exist_ok=True)
        if len(list(folder.glob("*.png"))) != len(labels):
            capture = cv2.VideoCapture(str(video))
            assert capture.isOpened(), video
            count = 0
            while True:
                if seconds_left() < 20:
                    raise TimeoutError("three-hour research deadline reached")
                ok, image = capture.read()
                if not ok:
                    break
                assert cv2.imwrite(str(folder / f"{count:05d}.png"), image,
                                   [cv2.IMWRITE_PNG_COMPRESSION, 3])
                count += 1
            capture.release()
            assert count == len(labels), (game, clip, count, len(labels))
        csv_dir = WORK / game / "csv"
        csv_dir.mkdir(exist_ok=True)
        (csv_dir / f"{clip}.csv").write_bytes(data)
    print("extracted", game, flush=True)


def evaluate(game, model):
    prefix = ROOT / "predictions" / f"{model}_{game}_"
    expected = len(list((ROOT / "test_videos" / game).glob("*.mp4")))
    if len(list(prefix.parent.glob(prefix.name + "*.json"))) == expected:
        print("already evaluated", game, model, flush=True)
        return
    args = [str(PYTHON), "src/main.py", "--config-name=eval",
            f"WASB_ROOT={ROOT.as_posix()}", f"dataset.root_dir={WORK.as_posix()}",
            f'dataset.test.matches=["{game}"]', "dataset.train.matches=[]",
            "dataloader.train_clip=false", "dataloader.test_num_workers=0",
            "dataloader.inference_video_num_workers=0",
            f"detector.model_path={(ROOT / 'weights' / model).as_posix()}"]
    env = dict(os.environ, WANDB_MODE="disabled",
               BLURBALL_AUDIT_PRED_DIR=str(ROOT / "predictions"),
               BLURBALL_AUDIT_MODEL=model)
    log = ROOT / f"eval_{model}_{game}.log"
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(args, cwd=AUTHOR, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=max(1, seconds_left() - 5))
    actual = len(list(prefix.parent.glob(prefix.name + "*.json")))
    assert actual == expected, (game, model, actual, expected)
    print("evaluated", game, model, expected, "clips", flush=True)


def cleanup_frames(game):
    target = (WORK / game / "frames").resolve()
    assert target.is_relative_to(WORK.resolve()) and target != WORK.resolve()
    shutil.rmtree(target)
    print("released frame cache", game, flush=True)


def main():
    with zipfile.ZipFile(ROOT / "all_csv_midpoint_annotations.zip") as archive:
        for game in ("22", "23", "24", "25"):
            if seconds_left() < 120:
                break
            extract_game(game, archive)
            for model in MODELS:
                if seconds_left() < 60:
                    return
                evaluate(game, model)
            cleanup_frames(game)


if __name__ == "__main__":
    main()
