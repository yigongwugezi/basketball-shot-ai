"""Frozen ResNet18 features for every frame in the VNL public split."""

import datetime as dt
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms


ROOT = Path(__file__).parent
ZIP = Path(r"local/data/public_data/VNL-STES/vnl_1.5_official_2026_09_28.zip")
OUT = ZIP.parent / "resnet18_full_frame_features"
END_UTC = dt.datetime(2026, 9, 27, 21, 0, tzinfo=dt.timezone.utc)


def main():
    assert ZIP.stat().st_size == 13024307624
    rows = [row for split in ("train", "val", "test")
            for row in json.loads((ROOT / f"vnl_public_{split}.json").read_text(encoding="utf-8"))]
    assert len(rows) == 1028 and len({r["video"] for r in rows}) == 1028
    torch.set_num_threads(4)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    process = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    done = 0
    with zipfile.ZipFile(ZIP) as archive:
        names = set(archive.namelist())
        for row in rows:
            if dt.datetime.now(dt.timezone.utc) >= END_UTC:
                print("deadline", done, flush=True)
                return
            video = row["video"]
            assert ".." not in Path(video).parts
            count = int(row["num_frames"])
            dest = OUT / f"{video}.npy"
            if dest.exists():
                assert np.load(dest, mmap_mode="r").shape == (count, 512)
                done += 1
                continue
            frames = []
            batch = []
            for frame in range(count):
                name = f"vnl_1.5/frames_224p/{video}/{frame:06d}.jpg"
                assert name in names, name
                with archive.open(name) as stream, Image.open(stream) as image:
                    batch.append(process(image.convert("RGB")))
                if len(batch) == 32 or frame == count - 1:
                    with torch.inference_mode():
                        vectors = model(torch.stack(batch).to(device)).cpu().numpy()
                    frames.extend(vectors)
                    batch.clear()
                if dt.datetime.now(dt.timezone.utc) >= END_UTC:
                    print("deadline_mid_video", video, flush=True)
                    return
            feature = np.asarray(frames, dtype=np.float32)
            assert feature.shape == (count, 512) and np.isfinite(feature).all()
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix(".tmp.npy")
            np.save(temporary, feature)
            temporary.replace(dest)
            done += 1
            if done % 25 == 0 or done == len(rows):
                print("rallies", done, "/", len(rows), "device", device, flush=True)


if __name__ == "__main__":
    main()
